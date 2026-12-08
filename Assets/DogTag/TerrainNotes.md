# Terrain Prototype

Only Unity assets are changed. This is an environment prototype, not a trained policy.

## Inspector

Stop Play mode, select DogTag Environment, and expand Rules:

- Mud Enabled: two fixed, symmetric, ground-level mud patches.
- Mud Speed Multiplier: 0.55 by default, applied equally to both roles and to sprint speed.
- Platform Enabled: one solid 1.2 m deck with two opposite 3.5 m ramps, no underpass.
- Platform Side Drops: scripted navigation may walk off the deck sides using one-way links.
- Max Drop Height: 1.5 m by default. Larger drops are not offered to scripted navigation.

Terrain features currently apply only to Steering mode. Dimensions shrink proportionally
below a 20 m arena. Obstacle and spawn placement reserve clearance around terrain.
Crowded layouts may contain fewer obstacles than requested. New rules apply at episode reset.
Use DogTag > Rebuild Preview to refresh the edit-mode view after changing settings.
Do not edit the generated Preview objects as the source of truth.

With the platform enabled, steering uses gravity and a ground-support collider. Dogs can
walk off the deck and fall back to the ground; there is no jump action. Turning and sprint
inputs are unchanged. Steering inertia axes are aligned to the body so its yaw-only rotation
constraints remain upright despite asymmetric head and foot colliders. Joints physics is unchanged.
Tags require 3D proximity and a clear line between the dogs, so solid
obstacles block tags. Distance shaping remains the existing horizontal distance reward.

## Algorithm Handoff

- Default: 37 steering observations and 3 continuous actions; no Python files changed.
- Obstacle rays and opponent visibility now originate at the current body elevation.
- Optional Include Terrain Observations adds seven steering values (44 total), including
  mud, elevation and vertical velocity; see TerrainObservations.md for the complete contract.
  Leave it OFF with current Python code. Slope and grounded state are not explicitly reported.
  Agree on the contract with the algorithm team before changing Python/model inputs.
- Steering scripted opponents use Unity NavMesh paths rebuilt after each episode layout.
  Mud has a traversal cost based on its speed multiplier (using conservative rectangular
  patch bounds). Chasers navigate to the opponent; runners choose reachable escape goals
  and reassess them every 0.4 s. A valid current goal gets a retention margin, so a nearly
  equivalent alternative does not cause a reversal. Scores include initial turn effort and
  proximity to the chaser along the first 4 m of the route. Runner waypoints advance
  monotonically until the goal changes; chasers continue to replan for their moving target.
  This is a fixed, full-map baseline,
  not learned behavior. Python-driven agents do not use this planner.
- Navigation reserves a 0.75 m radius for the head/body turning envelope. Very narrow gaps
  may be excluded rather than planned as routes that the physical body cannot turn through.
  Steering previews up to 1.5 m along the route when a direct NavMesh ray is clear, starting
  bends before the exact corner. It never shortcuts a drop link. Forward input follows the
  cosine of heading error, retaining motion on normal bends and pivoting for routes behind
  the body. Run/sprint top speeds, stamina rules, and capture range are unchanged.
- Scripted sprint requests no longer depend on opponent distance, for either role.
  Navigation still checks stamina, alignment, route distance, and active drop traversal.
- Side drops are generated on both deck sides after each layout rebuild. Each route needs
  actual arena floor below, room for the whole body, an unobstructed exit/descent volume,
  and at least one clear ground exit. No jump impulse or upward link is added. Once entering
  a drop, the scripted controller commits to a checked ground exit with no sprint rather
  than braking toward the landing marker or replanning back onto the deck in midair.
  It continues outward during descent only if the full-height exit corridor is clear;
  otherwise it uses the ground exit after reaching ground level. Mud and other dogs do
  not invalidate static landing safety. This does not guarantee a strategically good escape.
  The original escape goal and the waypoint after the drop are retained across landing,
  so the landing marker does not become a temporary target behind the runner.
  After clearing the exit, the remaining route is recalculated from the actual position.
  A passed waypoint is also skipped when the next segment is directly walkable, even if
  momentum carried the body more than 1 m beyond it or onto a different slope elevation.
- Environment parameter keys: mud_enabled, mud_speed_multiplier, platform_enabled,
  platform_side_drops, max_drop_height.
- Disable both terrain features for a flat baseline. Tags still require a clear line of sight.

## Checks

Stop Play mode and run DogTag > Check Terrain Physics. Checks cover mud detection and speed,
both ramp directions, solid sides, falling off the deck, blocked tags, toggles, and interface
dimensions. The checks use a disposable additive scene without saving or replacing your scene.
