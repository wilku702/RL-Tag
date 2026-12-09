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
| Steering, switch OFF | 37 | 3: move, turn, sprint |
| Steering, switch ON | 44 | The same 3 actions |
| Joints, either setting | 72 | Existing 21 joint actions |

Indices below are zero-based. The first 37 steering values retain their existing order
and meaning. Seven additional scalar float observations are appended:

| Index | Proposed Python name | Definition | Range |
| --- | --- | --- | --- |
| 37 | on_mud | Same predicate used for the current mud slowdown zone | 0 or 1 |
| 38 | elevation | (Own torso Y - standing torso height - arena floor Y) / arena side length | Clipped to [-1, 1] |
| 39 | opponent_relative_elevation | (Opponent torso Y - own torso Y) / arena side length | Clipped to [-1, 1] |
| 40 | vertical_velocity | Own world Y velocity / 8 metres per second | Clipped to [-1, 1] |
| 41 | mud_left_front | Distance to mud boundary at -45 degrees / 5 metres | [0, 1] |
| 42 | mud_front | Distance to mud boundary straight ahead / 5 metres | [0, 1] |
| 43 | mud_right_front | Distance to mud boundary at +45 degrees / 5 metres | [0, 1] |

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
and validation expect 37 steering observations and will reject the opt-in 44-value format.

When adopting the new format, the algorithm team needs to:

1. Agree on the fields, normalizations, range and visibility assumptions above.
2. Add the seven fields to the Python steering layout without shifting Joints indices.
3. Update environment validation/model input setup and the evaluation control-mode lookup.
4. Select the matching Unity observation format for Editor and standalone runs alike.
5. Use a compatible new model or explicitly migrate weights; old 37-input policies do not
   become 44-input policies automatically.

Neither C# action execution, reward rules, nor Scripted decision-making is changed by
this switch. Training is still the algorithm team's responsibility.

## Verification

Stop Play and run DogTag > Check Terrain Observations. This uses a disposable additive
scene, with no Python connection. It checks exact raw counts before ML-Agents padding,
legacy-prefix compatibility, declaration consistency, mud geometry/range, disabled mud,
height signs, vertical velocity, arena resize/translation and stable per-dog formats.
