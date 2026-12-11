# Terrain Observation Contract (Unity Side)

Status: implemented in C# as an opt-in prototype. No Python changes or trained model are
included. The algorithm team should review the sensing assumptions before adopting it.

## Enabling

Stop Play, select DogTag Environment, and enable Include Terrain Observations. The default
is OFF to preserve the current Python interface. Standalone players can use
`--dogtag-terrain-observations on` or `off`.

The format is captured per dog at creation. Changing the Inspector during Play does not
change existing sensors. Restart Play or rebuild/relaunch a player to change formats.

| Format | Observation count | Continuous actions |
| --- | --- | --- |
| Steering, switch OFF | 38 | 4: move, turn, sprint, bite |
| Steering, switch ON | 48 | The same 4 actions |
| Joints, either setting | 73 | 21 joint actions, then bite |

Every map includes `biting_crate` at index 37 and a final `bite` action. There is no
capability switch. Only Rail Yards shows carts and tracks; elsewhere bite is a no-op and
`biting_crate` is zero. Profile switching never changes the action/observation contract.
Existing Python code matches the base format; extended terrain sensing remains opt-in.

Indices below are zero-based. The first 38 steering values retain their existing order
and meaning. Ten additional scalar float observations are appended (the last three, the
minecart handle, were added later; models trained on the earlier 45-value format can be
widened onto this one with `dogtag.train --init`):

| Index | Proposed Python name | Definition | Range |
| --- | --- | --- | --- |
| 38 | on_mud | Same predicate used for the current mud slowdown zone | 0 or 1 |
| 39 | elevation | (Own torso Y - standing torso height - arena floor Y) / arena side length | Clipped to [-1, 1] |
| 40 | opponent_relative_elevation | (Opponent torso Y - own torso Y) / arena side length | Clipped to [-1, 1] |
| 41 | vertical_velocity | Own world Y velocity / 8 metres per second | Clipped to [-1, 1] |
| 42 | mud_left_front | Distance to mud boundary at -45 degrees / 5 metres | [0, 1] |
| 43 | mud_front | Distance to mud boundary straight ahead / 5 metres | [0, 1] |
| 44 | mud_right_front | Distance to mud boundary at +45 degrees / 5 metres | [0, 1] |
| 45 | cart_handle_x | Direction to the nearest minecart handle on the ground plane, unit vector in the dog's heading frame (x right); 0 without minecarts | [-1, 1] |
| 46 | cart_handle_z | The same, z forward | [-1, 1] |
| 47 | cart_handle_distance | Ground-plane distance to that handle / 10 metres, at most 1; 1 without minecarts | [0, 1] |

The handle is the grip point biting uses (`RailYard.SetBite`), from any minecart in the
Rail Yards or Closed Yards layout, held or not. Like the mud queries it is a map lookup:
walls do not hide it.

Mud directions are relative to the dog's horizontal heading. Zero is inside a patch;
one is no patch within range (or exactly at the range boundary). A patch four metres
ahead gives 0.8. Queries use the same elliptical footprints as the terrain slowdown,
not the conservative rectangular NavMesh cost areas. If mud is disabled, all three
distances are one and on_mud is zero.

These are local ground-plane MAP queries, not visual rays: walls and obstacles do not
occlude the mud lookup, and elevated dogs can sense nearby mud on the ground. on_mud
still uses the existing height tolerance, so being above a patch is not enough to slow
a dog on the deck. This is an explicit sensing assumption, not learned navigation.

Elevation is relative to the arena floor, NOT the distance to the nearest supporting
surface. On a 1.2 m platform in a 20 m arena it is 0.06; on flat ground it is about zero.
Relative elevation is negative if the opponent is lower. Vertical velocity is positive
while rising and negative while falling. No grounded flag or surface slope is added.

## Algorithm Team Handoff

Before connecting the current Python code, leave the switch OFF. The existing layout
and validation expect 38 steering observations and will reject the opt-in 45-value format.

When adopting the new format, the algorithm team needs to:

1. Agree on the fields, normalizations, range and visibility assumptions above.
2. Add the seven fields to the Python steering layout without shifting Joints indices.
3. Update environment validation/model input setup and the evaluation control-mode lookup.
4. Select the matching Unity observation format for Editor and standalone runs alike.
5. Train using the selected input format; a 38-input policy does not automatically accept
   45-input terrain observations.

Neither C# action execution, reward rules, nor Scripted decision-making is changed by
this switch. Training is still the algorithm team's responsibility.

## Verification

Stop Play and run DogTag > Check Terrain Observations. This uses a disposable additive
scene, with no Python connection. It checks exact raw counts before ML-Agents padding,
legacy-prefix compatibility, declaration consistency, mud geometry/range, disabled mud,
height signs, vertical velocity, arena resize/translation and stable per-dog formats.
