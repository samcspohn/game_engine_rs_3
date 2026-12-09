# Todo

## Gaps

- an edit can't clear a slot: an empty asset or entity is left out, so a
  model's value stands
- an empty asset inside a list is written as `""`, which a mesh reads back as
  "no mesh chosen"
- edits to an anonymous entity aren't recorded for undo
- saving names an anonymous entity `entity`, `entity1`, …
- the inspector header keeps the old name after a rename until reselected
- `test-game` doesn't build with `--profile editor` without the editor's env
  vars
- the release `test-game` build warns about an unused import
- a `GpuStep` can't draw yet: no per-camera scene-pass hook, which particles
  need

- physics: a collider on a child entity isn't merged into its parent's body,
  and under a moving parent it is rebuilt as a fixed body every step
- physics: writing a dynamic body's transform doesn't move its body, so a
  script calls `physics::set_pose`
- physics: a script that writes a component's fields must call
  `World::changed::<T>`, or physics never sees the write
- physics: `rapier-parallel` runs on a rayon pool of its own, not the engine's
- physics: `native` colors contacts on one thread
- physics: a `native` constraint always holds 4 points, so the solver is
  memory-bound past 32 threads
- physics: rapier's `moved` gathers poses on one thread, 2.8 ms at 80,000
  bodies
- physics: per-object sleep, so a jostle wakes only the sleepers the motion
  reaches, see the physics note
- physics: `avbd` brakes a box sliding over a mesh too hard at 1/60 and below,
  4.4 m at 1/120 where `native` slides 6 m
- physics: one box in 1M fell through the floor in `avbd`, at step 480 of a
  1,024-pile drop
- physics: pair search takes 12 ms more on the 1M bench's `--terrain`, from
  walking the mesh's triangle tree once per body
- pool: about 1 run in 4 with real-time cores left out holds a `sim_update`
  floor near 290 µs instead of 150 for the whole run, cause unknown
- pool: the fountain's sweep waits on the one or two workers whose slices
  hold the most projectiles, because each claims its two tasks whole
- numa: a frame's dispatch while physics holds participants isn't bound for
- physics: the fountain scene has 6 bodies, so ray casts through a big tree
  are untimed
- physics: run the experiments in the physics-million-awake note
- physics: `islands` finds islands after the narrowphase, so contacts aren't
  made per island yet, and its prepare takes 31–43 ms at 1M
- physics: `islands` on one huge pile waits once per block color per
  iteration, 1.6× the solve of `islands-async`
- physics: `avbd` keeps 4 point places per constraint, filled or not
- physics: `avbd`'s slowest step on one 1M pile is still 574 ms against a p95
  of 477, cause not traced
- physics: `islands-async` drives boxes through the floor with blocks of 128
- physics: `avbd` doesn't pin sticking contact points, the paper's static
  friction aid
- physics: the resting trees rebuild whole on most new sleepers while the big
  tree is small, 47 times in the 1M bench's first 100 steps, each scanning
  every body
- physics: mixed piles take 90 ms in avbd's body pass while falling, against
  65 for boxes
- physics: try walking each leaf of a pair-search group from the lowest node
  that holds all the group's hits, instead of checking the group's hit list
- physics: try walking each pair-search hit up while both children of its
  parent are hits too, so a group's hits form a few dense subtrees to walk
  instead of one list
- physics: only `avbd`'s solve buffers sit on their team's node. Trees, pairs,
  coloring and sleep still use main's memory

## Put off

- moving a resource file breaks the scenes that point at it
- resources that live inside a scene (`["#name"]`) aren't built
- scene values are held as JSON in memory
- *Make unique* for a resource isn't built
- *reload scene* doesn't re-read the scenes an instance uses
- quitting doesn't ask about unsaved changes
- the packager ships all of `assets/` and `scenes/`, used or not
- a project that is only scenes has no stock player binary to package
- no written Vulkan feature floor, and no clean failure below it
- no asset cooking: no transcode, pre-bake or pack file
- no PhysX physics backend yet
- no shape casts, overlap queries, joints or collision events
- rapier has no queries, because only `native` hands out a snapshot
- pushes made to a world with no bodies are kept until it gets one
- body changes reach `native` one step late, after the step that was already
  prepared
- Windows doesn't find the GPU's NUMA node, so `ENGINE_GPU_NODE_AFFINITY=1`
  does nothing there
- engine-render doesn't build on Windows, because `debug_input` uses Unix
  sockets
- world: a boundary's destroys are still checked, collected and unlinked on
  one thread, part of the fountain's 1.1 ms boundary at 1M a second
- render: a `MeshRenderer` never releases its mesh or material reference, so
  the counts only grow and wrap after about 72 minutes at 1M spawns a second.
  Fix it with mesh reclamation, releasing in `Drop` through a per-thread queue
- world: names are claimed on one thread, one sibling-map insert each, and
  the interner is one lock, so a named batch doesn't scale with the pool
- world: a batch has one parent. Several would need its new children
  gathered by parent, then each parent locked once to splice them in
