//! NUMA topology, CPU cores and thread pinning.
//!
//! Linux reads `/sys`, and Windows asks for its CPU sets. A CPU's index on Windows is
//! its processor group times the bits in a `usize`, plus its place in the group, so it
//! matches a group affinity mask. Other systems report no topology and leave threads
//! unpinned. See docs/notes/thread-pool.md.

#[cfg(not(windows))]
use std::fs;
use std::io;

/// One NUMA node: its id and the list of logical CPU indices it
/// contains, by the same CPU index as [`current_affinity`].
#[derive(Debug, Clone)]
pub struct NumaNode {
    pub id: u32,
    pub cpus: Vec<usize>,
}

/// Snapshot of the machine's NUMA topology, in node-id order.
#[derive(Debug, Clone)]
pub struct NumaTopology {
    nodes: Vec<NumaNode>,
}

impl NumaTopology {
    /// Probe `/sys/devices/system/node/`. Returns the list of online
    /// nodes and their CPU sets. Fails (returns `Err`) if `/sys` is
    /// unavailable or any node's `cpulist` is missing/malformed.
    #[cfg(not(windows))]
    pub fn detect() -> io::Result<Self> {
        let online_path = "/sys/devices/system/node/online";
        let online = fs::read_to_string(online_path)?;
        let node_ids = parse_cpulist(online.trim()).map_err(io::Error::other)?;
        if node_ids.is_empty() {
            return Err(io::Error::other(format!(
                "{online_path} reported no online nodes",
            )));
        }

        let mut nodes = Vec::with_capacity(node_ids.len());
        for id in node_ids {
            let path = format!("/sys/devices/system/node/node{id}/cpulist");
            let s = fs::read_to_string(&path)?;
            let cpus = parse_cpulist(s.trim()).map_err(io::Error::other)?;
            nodes.push(NumaNode {
                id: id as u32,
                cpus,
            });
        }
        Ok(Self { nodes })
    }

    #[cfg(windows)]
    pub fn detect() -> io::Result<Self> {
        let mut nodes: Vec<NumaNode> = Vec::new();
        for c in win::cpus() {
            match nodes.iter_mut().find(|n| n.id == c.node) {
                Some(n) => n.cpus.push(c.cpu),
                None => nodes.push(NumaNode {
                    id: c.node,
                    cpus: vec![c.cpu],
                }),
            }
        }
        nodes.sort_by_key(|n| n.id);
        Ok(Self { nodes })
    }

    /// Synthesize a 1-node topology containing the given CPU ids.
    /// Use as a deliberate fallback when `/sys/devices/system/node/`
    /// is not available (e.g. some container / WSL setups).
    pub fn single_node(cpus: Vec<usize>) -> Self {
        Self {
            nodes: vec![NumaNode { id: 0, cpus }],
        }
    }

    pub fn nodes(&self) -> &[NumaNode] {
        &self.nodes
    }
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Return the node id containing `cpu`, or `None` if no node owns
    /// it (shouldn't happen on a well-formed system).
    pub fn node_of_cpu(&self, cpu: usize) -> Option<u32> {
        for n in &self.nodes {
            if n.cpus.contains(&cpu) {
                return Some(n.id);
            }
        }
        None
    }

    /// CPUs belonging to `node`, or `None` if the node isn't present.
    pub fn cpus_of_node(&self, node: u32) -> Option<&[usize]> {
        self.nodes
            .iter()
            .find(|n| n.id == node)
            .map(|n| n.cpus.as_slice())
    }
}

/// NUMA node the discrete GPU is attached to, from
/// `/sys/class/drm/card*/device/numa_node`. `None` when there is no DRM
/// card, or the kernel reports `-1` (no affinity — single-socket boxes and
/// most consumer hardware).
///
/// This matters far more than it looks. The scatter compute pulls dirty
/// transforms straight out of *host-cached* staging, so every read has to
/// snoop whichever socket's caches hold the freshly-written lines. With
/// staging writers spread over both sockets of a 2P box, the GPU pays a
/// remote-node fetch (distance 32 vs 10 here) for most of the 8 MB: the
/// scatter measures ~673µs unbound versus ~320µs with the writers confined
/// to the GPU's node. Binding the *pages* (`mbind`/`set_mempolicy`) does
/// nothing for this — the cost is cache residency, not page residency.
#[cfg(target_os = "linux")]
pub fn gpu_numa_node() -> Option<u32> {
    let mut best = None;
    for entry in fs::read_dir("/sys/class/drm").ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let name = name.to_str()?;
        // `card0`, but not the `card0-DP-1` connector subdirectories.
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let raw = match fs::read_to_string(entry.path().join("device/numa_node")) {
            Ok(s) => s,
            Err(_) => continue,
        };
        if let Ok(node) = raw.trim().parse::<i32>() {
            if node >= 0 {
                best = Some(node as u32);
                break;
            }
        }
    }
    best
}

/// Note: Windows doesn't look for the GPU's node yet.
#[cfg(not(target_os = "linux"))]
pub fn gpu_numa_node() -> Option<u32> {
    None
}

/// Restrict the **calling thread** to `cpus` via `sched_setaffinity`.
///
/// Call this on the main thread before spawning the worker pool: threads
/// inherit the creating thread's affinity mask, so one call covers every
/// worker. Equivalent to launching under `numactl --cpunodebind=<node>`.
#[cfg(target_os = "linux")]
pub fn restrict_affinity_to(cpus: &[usize]) -> io::Result<()> {
    if cpus.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "restrict_affinity_to called with an empty CPU set",
        ));
    }
    // SAFETY: `set` is zero-initialised then populated only with CPU
    // indices below `CPU_SETSIZE` (checked below), and `sched_setaffinity`
    // is passed the matching size. pid 0 = calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            if c >= libc::CPU_SETSIZE as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("cpu {c} exceeds CPU_SETSIZE"),
                ));
            }
            libc::CPU_SET(c, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Note: Windows threads don't take on their creator's CPUs, unlike Linux.
/// A thread can only be bound within one processor group, so a set over several groups is a CPU set hint.
#[cfg(windows)]
pub fn restrict_affinity_to(cpus: &[usize]) -> io::Result<()> {
    use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadGroupAffinity, SetThreadSelectedCpuSets,
    };
    let Some(&first) = cpus.first() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "restrict_affinity_to called with an empty CPU set",
        ));
    };
    let group = first / win::BITS;
    let ok = if cpus.iter().all(|c| c / win::BITS == group) {
        let affinity = GROUP_AFFINITY {
            Mask: cpus.iter().fold(0, |m, c| m | 1 << (c % win::BITS)),
            Group: group as u16,
            Reserved: [0; 3],
        };
        // SAFETY: `affinity` outlives the call, and a null previous affinity is allowed.
        unsafe { SetThreadGroupAffinity(GetCurrentThread(), &affinity, std::ptr::null_mut()) }
    } else {
        let all = win::cpus().iter().filter(|c| cpus.contains(&c.cpu));
        let ids: Vec<u32> = all.map(|c| c.id).collect();
        // SAFETY: `ids` holds `ids.len()` CPU set ids and outlives the call.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) }
    };
    match ok {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn restrict_affinity_to(_cpus: &[usize]) -> io::Result<()> {
    Ok(())
}

/// The CPUs that share `cpu`'s core, itself included, or `None` where `/sys` doesn't say.
#[cfg(not(windows))]
fn siblings(cpu: usize) -> Option<Vec<usize>> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    let list = std::fs::read_to_string(path).ok();
    list.and_then(|s| parse_cpulist(s.trim()).ok())
}

#[cfg(windows)]
fn siblings(cpu: usize) -> Option<Vec<usize>> {
    let core = win::cpus().iter().find(|c| c.cpu == cpu)?.core;
    let same = win::cpus().iter().filter(|c| c.core == core);
    Some(same.map(|c| c.cpu).collect())
}

/// Puts every core's first thread before any core's second, and keeps the order otherwise.
/// Note: so a dispatch of one thread per core lands on separate cores, on every node.
pub fn cores_first(cpus: &mut [usize]) {
    cpus.sort_by_key(|&cpu| {
        siblings(cpu)
            .and_then(|l| l.iter().position(|&c| c == cpu))
            .unwrap_or(0)
    });
}

/// `cpus` without every core that holds a CPU in `avoid`, or all of `cpus` if that leaves none.
/// Note: a worker sharing a core with a busy real-time thread slows every dispatch.
pub fn cores_without(cpus: &[usize], avoid: &[usize]) -> Vec<usize> {
    let shared = |&cpu: &usize| {
        let core = siblings(cpu).unwrap_or_else(|| vec![cpu]);
        core.iter().any(|c| avoid.contains(c))
    };
    let kept: Vec<usize> = cpus.iter().copied().filter(|c| !shared(c)).collect();
    if kept.is_empty() { cpus.to_vec() } else { kept }
}

/// The CPUs that other processes' real-time threads last ran on.
/// Note: such a thread wakes on that CPU again and preempts any normal thread there.
#[cfg(target_os = "linux")]
pub fn realtime_cpus() -> Vec<usize> {
    let me = std::process::id().to_string();
    let stat = |path: std::path::PathBuf| -> Option<Vec<String>> {
        let s = fs::read_to_string(path).ok()?;
        Some(
            s[s.rfind(')')? + 2..]
                .split(' ')
                .map(str::to_owned)
                .collect(),
        )
    };
    let mut cpus = Vec::new();
    for proc in fs::read_dir("/proc").into_iter().flatten().flatten() {
        let name = proc.file_name().to_string_lossy().into_owned();
        // Note: kernel threads are children of kthreadd, pid 2.
        let user = stat(proc.path().join("stat")).is_some_and(|f| f[1] != "0" && f[1] != "2");
        if name == me || !name.bytes().all(|b| b.is_ascii_digit()) || !user {
            continue;
        }
        for task in fs::read_dir(proc.path().join("task"))
            .into_iter()
            .flatten()
            .flatten()
        {
            // Fields 39 and 41 of `stat` are the last CPU and the scheduling policy.
            if let Some(f) = stat(task.path().join("stat"))
                && matches!(f[38].as_str(), "1" | "2" | "6")
                && let Ok(cpu) = f[36].parse()
            {
                cpus.push(cpu);
            }
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

#[cfg(not(target_os = "linux"))]
pub fn realtime_cpus() -> Vec<usize> {
    Vec::new()
}

/// How many cores `cpus` are on. Each CPU counts as its own core where `/sys` doesn't say.
pub fn cores(cpus: &[usize]) -> usize {
    let core = |&cpu: &usize| {
        siblings(cpu)
            .and_then(|l| l.first().copied())
            .unwrap_or(cpu)
    };
    cpus.iter()
        .map(core)
        .collect::<std::collections::HashSet<_>>()
        .len()
}

/// The calling thread's current CPU affinity mask, as a CPU index list.
///
/// Pair with [`restrict_affinity_to`] to bind a *pool* rather than the
/// process: narrow the mask, spawn the pool (workers inherit the creating
/// thread's mask), then restore. That gives node-local workers without
/// confining anything else.
#[cfg(target_os = "linux")]
pub fn current_affinity() -> io::Result<Vec<usize>> {
    // SAFETY: `set` is zero-initialised and passed with its own size;
    // pid 0 = calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect())
    }
}

/// Note: a Windows thread may also be moved to any other processor group, so every CPU outside its own group counts.
/// CPUs that Game Mode keeps for another process don't.
#[cfg(windows)]
pub fn current_affinity() -> io::Result<Vec<usize>> {
    use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadGroupAffinity};
    let mut a = GROUP_AFFINITY::default();
    // SAFETY: `a` is a valid place for the call to write.
    if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut a) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let allowed =
        |c: usize| c / win::BITS != a.Group as usize || a.Mask >> (c % win::BITS) & 1 == 1;
    let cpus = win::cpus().iter().filter(|c| c.ours && allowed(c.cpu));
    Ok(cpus.map(|c| c.cpu).collect())
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn current_affinity() -> io::Result<Vec<usize>> {
    Ok(Vec::new())
}

#[cfg(windows)]
mod win {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::SystemInformation::{
        CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// CPUs in one processor group, which is also the bits in a group affinity mask.
    pub const BITS: usize = usize::BITS as usize;

    pub struct Cpu {
        pub cpu: usize,
        /// The CPU set id that `SetThreadSelectedCpuSets` takes.
        pub id: u32,
        /// Processor group, and the first CPU of the core within it.
        pub core: (u16, u8),
        pub node: u32,
        /// False when Game Mode keeps it for another process.
        pub ours: bool,
    }

    /// Every logical CPU in the machine, read once.
    pub fn cpus() -> &'static [Cpu] {
        static CPUS: OnceLock<Vec<Cpu>> = OnceLock::new();
        CPUS.get_or_init(|| {
            let mut len = 0;
            // SAFETY: a null buffer only asks for the length.
            unsafe {
                GetSystemCpuSetInformation(
                    std::ptr::null_mut(),
                    0,
                    &mut len,
                    GetCurrentProcess(),
                    0,
                )
            };
            let mut buf = vec![0u8; len as usize];
            // SAFETY: `buf` holds `len` bytes.
            let ok = unsafe {
                GetSystemCpuSetInformation(
                    buf.as_mut_ptr().cast(),
                    len,
                    &mut len,
                    GetCurrentProcess(),
                    0,
                )
            };
            assert!(
                ok != 0,
                "GetSystemCpuSetInformation failed: {}",
                std::io::Error::last_os_error()
            );
            let mut out = Vec::new();
            let mut at = 0;
            while at < len as usize {
                // SAFETY: the buffer holds whole entries back to back, each led by its size.
                let e = unsafe {
                    buf.as_ptr()
                        .add(at)
                        .cast::<SYSTEM_CPU_SET_INFORMATION>()
                        .read_unaligned()
                };
                at += e.Size as usize;
                if e.Type != CpuSetInformation {
                    continue;
                }
                // SAFETY: a `CpuSetInformation` entry holds a CPU set.
                let s = unsafe { e.Anonymous.CpuSet };
                // SAFETY: the flags are plain bits.
                let flags = unsafe { s.Anonymous1.AllFlags };
                out.push(Cpu {
                    cpu: s.Group as usize * BITS + s.LogicalProcessorIndex as usize,
                    id: s.Id,
                    core: (s.Group, s.CoreIndex),
                    node: s.NumaNodeIndex as u32,
                    // Note: bit 1 is allocated and bit 2 is allocated to this process.
                    ours: flags & 0b110 != 0b010,
                });
            }
            out
        })
    }
}

#[cfg(not(windows))]
/// Parse a Linux-style cpulist string: `"0-3,8,12-15"` → `[0,1,2,3,8,12,13,14,15]`.
/// Used for both `/sys/.../online` (where the values are node ids) and
/// `/sys/.../nodeN/cpulist` (where they are CPU ids).
fn parse_cpulist(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            let lo: usize = a
                .parse()
                .map_err(|_| format!("bad cpulist range start: {a:?}"))?;
            let hi: usize = b
                .parse()
                .map_err(|_| format!("bad cpulist range end:   {b:?}"))?;
            if hi < lo {
                return Err(format!("inverted cpulist range: {lo}-{hi}"));
            }
            for v in lo..=hi {
                out.push(v);
            }
        } else {
            out.push(
                part.parse()
                    .map_err(|_| format!("bad cpulist value: {part:?}"))?,
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(windows))]
    #[test]
    fn cpulist_parses_ranges_and_singletons() {
        assert_eq!(parse_cpulist("0-3").unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpulist("0").unwrap(), vec![0]);
        assert_eq!(
            parse_cpulist("0-3,8,12-15").unwrap(),
            vec![0, 1, 2, 3, 8, 12, 13, 14, 15],
        );
        assert_eq!(parse_cpulist("").unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn single_node_topology_round_trip() {
        let t = NumaTopology::single_node(vec![0, 1, 2, 3]);
        assert_eq!(t.num_nodes(), 1);
        assert_eq!(t.node_of_cpu(2), Some(0));
        assert_eq!(t.node_of_cpu(99), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cores_without_drops_the_whole_core_and_never_every_cpu() {
        let cpus = current_affinity().unwrap();
        let core = siblings(cpus[0]).unwrap_or_else(|| vec![cpus[0]]);
        let kept = cores_without(&cpus, &core[..1]);
        assert!(
            kept.iter().all(|c| !core.contains(c)),
            "{core:?} in {kept:?}"
        );
        assert_eq!(cores_without(&cpus, &cpus), cpus);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cores_first_puts_no_cores_second_thread_before_another_cores_first() {
        let mut cpus = current_affinity().unwrap();
        // Note: reversed, because the kernel's order is already cores first on some machines.
        cpus.reverse();
        cores_first(&mut cpus);
        let first_of_core = |cpu: usize| {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            parse_cpulist(std::fs::read_to_string(path).unwrap().trim()).unwrap()[0] == cpu
        };
        let firsts = cpus.iter().take_while(|&&c| first_of_core(c)).count();
        assert!(
            cpus[firsts..].iter().all(|&c| !first_of_core(c)),
            "{cpus:?}"
        );
    }
}
