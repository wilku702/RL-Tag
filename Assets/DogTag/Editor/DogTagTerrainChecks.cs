using System;
using Unity.MLAgents.Actuators;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace DogTag.EditorTools
{
    /// <summary>Deterministic physics smoke tests; no Python connection or trained policy needed.</summary>
    public static class DogTagTerrainChecks
    {
        [MenuItem("DogTag/Check Terrain Physics")]
        public static void Run()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode)
                throw new InvalidOperationException("Stop Play mode before running terrain checks.");
            if (Application.isBatchMode)
                EditorSceneManager.OpenScene(DogTagMenu.ScenePath);
            var previous = SceneManager.GetActiveScene();
            if (string.IsNullOrEmpty(previous.path))
                throw new InvalidOperationException("Save the untitled scene before running terrain checks.");
            var scratch = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            var simulation = Physics.simulationMode;
            try
            {
                Physics.simulationMode = SimulationMode.Script;
                var root = new GameObject("Terrain Test");
                root.SetActive(false);
                var env = root.AddComponent<DogTagEnvironment>();
                env.rules.obstacleCount = 0;
                env.rules.mudEnabled = true;
                env.rules.platformEnabled = true;
                var arena = new GameObject("Arena").AddComponent<TagArena>();
                arena.BuildPreview(env);
                var bodies = arena.GetComponentsInChildren<DogBody>();
                var body = bodies[0];
                bodies[1].Torso.isKinematic = true;
                bodies[1].Place(new Vector3(8f, 0f, 8f), 0f);
                Physics.SyncTransforms();
                CheckUprightTurns(body);

                var muddy = new Vector3(-5.8f, DogBody.StandHeight, 0f);
                Require(arena.Terrain.IsMud(muddy), "Mud centre detected");
                Require(!arena.Terrain.IsMud(new Vector3(0f, DogBody.StandHeight, 0f)), "Deck is not mud");
                Require(!arena.Terrain.IsMud(muddy + Vector3.up * 1.2f), "Mud does not affect elevated bodies");
                Require(Mathf.Abs(arena.MovementMultiplier(muddy) - 0.55f) < 0.001f, "Mud multiplier");
                Require(arena.MovementMultiplier(new Vector3(8f, DogBody.StandHeight, 0f)) == 1f,
                    "Speed restored off mud");
                Require(arena.Terrain.BlocksPlacement(Vector3.zero, 0.9f), "Platform reserved for spawns");
                Require(!arena.Terrain.BlocksPlacement(new Vector3(8f, 0f, 8f), 0.9f), "Open ground available");

                CrossPlatform(body, -6.5f, 0f, arena.Terrain.PlatformHeight);
                CrossPlatform(body, 6.5f, 180f, arena.Terrain.PlatformHeight);

                body.Place(new Vector3(-3.5f, 0f, 0f), 90f);
                Physics.SyncTransforms();
                Advance(body, 150, 2f);
                Require(body.Position.x < -1.7f && body.Position.y < 0.8f, "Solid side blocks entry and climbing");

                body.Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), 90f);
                Physics.SyncTransforms();
                Advance(body, 150, 2f);
                Require(body.Position.x > 3f && Mathf.Abs(body.Position.y - DogBody.StandHeight) < 0.08f,
                    "Walking off deck lands on ground");

                body.Place(new Vector3(-5.8f, 0f, -0.8f), 0f);
                Physics.SyncTransforms();
                Advance(body, 30, 4.5f * arena.MovementMultiplier(muddy));
                Require(Mathf.Abs(body.Velocity.z - 4.5f * 0.55f) < 0.15f, "Mud movement speed");

                for (var i = 0; i < 2; i++)
                {
                    var holder = new GameObject("Inactive Agent " + i);
                    holder.SetActive(false);
                    var agent = holder.AddComponent<DogAgent>();
                    agent.Body = bodies[i];
                    agent.Arena = arena;
                    agent.Index = i;
                    arena.Dogs[i] = agent;
                }
                body.Place(new Vector3(5f, 0f, 5f), 0f);
                bodies[1].Place(new Vector3(5.8f, 0f, 5f), 0f);
                Physics.SyncTransforms();
                Require(arena.CanTag(arena.Dogs[0], arena.Dogs[1]), "Clear nearby tag");
                var blocker = GameObject.CreatePrimitive(PrimitiveType.Cube);
                blocker.transform.position = new Vector3(5.4f, 0.6f, 5f);
                blocker.transform.localScale = new Vector3(0.1f, 1.2f, 1f);
                Physics.SyncTransforms();
                Require(!arena.CanTag(arena.Dogs[0], arena.Dogs[1]), "No tag through solid barrier");
                UnityEngine.Object.DestroyImmediate(blocker);
                body.Place(Vector3.zero, 0f);
                bodies[1].Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), 0f);
                Physics.SyncTransforms();
                Require(!arena.CanTag(arena.Dogs[0], arena.Dogs[1]), "No tag between ground and deck");

                arena.Navigation.Rebuild(arena);
                CheckSprintDistance(arena, bodies);
                CheckSideDrops(arena, bodies);
                CheckRunnerDecisions(arena, bodies);
                CheckRampCorners(arena, bodies);
                CheckTransitionMotion(arena, bodies);
                var path = new UnityEngine.AI.NavMeshPath();
                var groundStart = new Vector3(4f, DogBody.StandHeight, 0f);
                var deckTarget = new Vector3(0f, arena.Terrain.PlatformHeight + DogBody.StandHeight, 0f);
                Require(arena.Navigation.FindPath(groundStart, deckTarget, path), "Route from ground via ramp to deck");
                body.Place(new Vector3(4f, 0f, 0f), 270f);
                bodies[1].Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), 0f);
                arena.Dogs[0].ResetState(true);
                arena.Dogs[0].heuristic = HeuristicMode.Scripted;
                Physics.SyncTransforms();
                var approached = DriveScripted(arena.Dogs[0], 1000, bodies[1].Position);
                Debug.Log($"Scripted chase: end={body.Position}, nearest={approached}");
                Require(approached < arena.Rules.tagRange, "Scripted chaser reaches opponent on deck");

                body.Place(new Vector3(-5.8f, 0f, 0f), 90f);
                arena.Dogs[0].ResetState(false);
                Physics.SyncTransforms();
                var start = body.Position;
                DriveScripted(arena.Dogs[0], 400, new Vector3(100f, 0f, 100f));
                Require(Vector3.Distance(start, body.Position) > 3f && !arena.Terrain.IsMud(body.Position),
                    "Scripted runner leaves mud instead of circling");
                CheckScriptedPair(arena, bodies);

                arena.Terrain.Configure(20f, false, false);
                Require(!arena.Terrain.IsMud(muddy), "Mud toggle off");
                Require(!arena.Terrain.BlocksPlacement(Vector3.zero, 0.9f), "Platform toggle off");
                body.ConfigureTerrainMovement(false);
                Require(!body.Torso.useGravity &&
                    (body.Torso.constraints & RigidbodyConstraints.FreezePositionY) != 0, "Flat movement restored");
                Require(DogAgent.SharedObservationSize == 38 && DogAgent.SteeringActionSize == 4,
                    "Existing interface dimensions unchanged");
                foreach (var size in new[] { 8f, 20f, 50f })
                {
                    env.rules.arenaSize = size;
                    env.rules.obstacleCount = TagArena.MaxObstacles;
                    var layout = new GameObject("Spawn Check " + size).AddComponent<TagArena>();
                    layout.transform.position = new Vector3(size * 10f, 0f, 0f);
                    layout.BuildPreview(env);
                    Physics.SyncTransforms();
                    layout.Navigation.Rebuild(layout);
                    var layoutBodies = layout.GetComponentsInChildren<DogBody>();
                    Require(layout.Navigation.FindPath(layoutBodies[0].Position, layoutBodies[1].Position, path),
                        "Navigation connects spawns in offset arena " + size);
                    foreach (var dog in layout.GetComponentsInChildren<DogBody>())
                    {
                        var p = dog.Position - layout.Center;
                        Require(!layout.Terrain.BlocksPlacement(p, 0.9f), "Safe terrain spawn, arena " + size);
                        Require(Mathf.Abs(p.x) <= size * 0.5f - 1f && Mathf.Abs(p.z) <= size * 0.5f - 1f,
                            "Spawn inside fence, arena " + size);
                        foreach (var collider in layout.GetComponentsInChildren<Collider>())
                        {
                            if (collider.attachedRigidbody != null || collider.name == "Floor") continue;
                            Require((collider.ClosestPoint(dog.Position) - dog.Position).sqrMagnitude > 0.04f,
                                "Spawn clear of " + collider.name + ", arena " + size);
                        }
                    }
                    UnityEngine.Object.DestroyImmediate(layout.gameObject);
                }
                Debug.Log("TERRAIN_CHECKS_PASSED");
            }
            finally
            {
                Physics.simulationMode = simulation;
                EditorSceneManager.CloseScene(scratch, true);
                SceneManager.SetActiveScene(previous);
            }
        }

        static void CrossPlatform(DogBody body, float startZ, float yaw, float height)
        {
            body.Place(new Vector3(0f, 0f, startZ), yaw);
            Physics.SyncTransforms();
            var maximum = body.Position.y;
            var tilt = 0f;
            for (var step = 0; step < 340; step++)
            {
                body.Steer(1f, 0f, 2f, 0.02f);
                Physics.Simulate(0.02f);
                maximum = Mathf.Max(maximum, body.Position.y);
                tilt = Mathf.Max(tilt, Vector3.Angle(body.Torso.rotation * Vector3.up, Vector3.up));
            }
            Debug.Log($"Ramp traversal: start={startZ}, end={body.Position}, maximumHeight={maximum}");
            Require(maximum > height + DogBody.StandHeight - 0.15f, "Climbed ramp onto deck");
            Require(body.Position.z * Mathf.Sign(startZ) < -5.5f, "Exited opposite ramp");
            Require(Mathf.Abs(body.Position.y - DogBody.StandHeight) < 0.08f, "Returned to ground height");
            Require(tilt < 1f, "Body stays upright across ramps");
        }

        static void CheckUprightTurns(DogBody body)
        {
            var maximum = new float[2];
            for (var mode = 0; mode < 2; mode++)
            {
                body.ConfigureTerrainMovement(mode == 1);
                body.Place(new Vector3(-7f, 0f, -7f), 0f);
                Physics.SyncTransforms();
                Debug.Log($"Turn check terrain={mode == 1}, inertia rotation={body.Torso.inertiaTensorRotation.eulerAngles}");
                for (var step = 0; step < 600; step++)
                {
                    body.Steer(0f, 1f, body.runSpeed, 0.02f);
                    Physics.Simulate(0.02f);
                    maximum[mode] = Mathf.Max(maximum[mode],
                        Vector3.Angle(body.Torso.rotation * Vector3.up, Vector3.up));
                }
                Debug.Log($"Turn check terrain={mode == 1}, maximum tilt={maximum[mode]}");
            }
            Require(maximum[0] < 1f, "Flat steering stays upright during sustained turns");
            Require(maximum[1] < 1f, "Terrain steering stays upright during sustained turns");
        }

        static void Advance(DogBody body, int steps, float speed)
        {
            for (var step = 0; step < steps; step++)
            {
                body.Steer(1f, 0f, speed, 0.02f);
                Physics.Simulate(0.02f);
            }
        }

        static float DriveScripted(DogAgent agent, int steps, Vector3 target)
        {
            var actions = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            var nearest = float.PositiveInfinity;
            for (var step = 0; step < steps; step++)
            {
                if (step % agent.Arena.Env.DecisionPeriod == 0) agent.Heuristic(actions);
                agent.OnActionReceived(actions);
                Physics.Simulate(0.02f);
                if (Vector3.Angle(agent.Body.Torso.rotation * Vector3.up, Vector3.up) >= 1f)
                    throw new InvalidOperationException("Scripted navigation tilted the steering body.");
                nearest = Mathf.Min(nearest, Vector3.Distance(agent.Body.Position, target));
                if (nearest < 0.8f) break;
            }
            return nearest;
        }

        static void CheckScriptedPair(TagArena arena, DogBody[] bodies)
        {
            bodies[0].Place(new Vector3(1f, arena.Terrain.PlatformHeight, 0f), 270f);
            bodies[1].Torso.isKinematic = false;
            bodies[1].Place(new Vector3(-5.8f, 0f, 0f), 90f);
            var actions = new ActionBuffers[2];
            var starts = new[] { bodies[0].Position, bodies[1].Position };
            var displacement = new float[2];
            for (var i = 0; i < 2; i++)
            {
                arena.Dogs[i].ResetState(i == 0);
                arena.Dogs[i].heuristic = HeuristicMode.Scripted;
                actions[i] = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            }
            Physics.SyncTransforms();
            for (var step = 0; step < 1500; step++)
            {
                for (var i = 0; i < 2; i++)
                {
                    if (step % arena.Env.DecisionPeriod == 0) arena.Dogs[i].Heuristic(actions[i]);
                    arena.Dogs[i].OnActionReceived(actions[i]);
                }
                Physics.Simulate(0.02f);
                for (var i = 0; i < 2; i++)
                {
                    displacement[i] = Mathf.Max(displacement[i], Vector3.Distance(starts[i], bodies[i].Position));
                    if (Vector3.Angle(bodies[i].Torso.rotation * Vector3.up, Vector3.up) >= 1f)
                        throw new InvalidOperationException("Scripted pair tilted a steering body.");
                }
                if (arena.CanTag(arena.Dogs[0], arena.Dogs[1])) break;
            }
            Debug.Log($"Scripted pair maximum displacement: chaser={displacement[0]}, runner={displacement[1]}");
            Require(displacement[0] > 3f && displacement[1] > 3f,
                "Both scripted dogs navigate away from the deck/mud starting positions");
        }

        static void CheckSideDrops(TagArena arena, DogBody[] bodies)
        {
            var navigation = arena.Navigation;
            Require(navigation.DropRoutes.Count == 6, "Safe side-drop lanes on both deck sides");
            var route = navigation.DropRoutes[4];
            var outward = Vector3.right;
            Require(navigation.TrySafeDrop(route.start, route.end, outward, out _), "Clear drop is safe");
            Require(!navigation.TrySafeDrop(route.start, new Vector3(30f, 0f, 0f), outward, out _),
                "Reject out-of-arena landing");
            var maximumHeight = arena.Rules.maxDropHeight;
            arena.Rules.maxDropHeight = 0.3f;
            Require(!navigation.TrySafeDrop(route.start, route.end, outward, out _), "Reject excessive drop height");
            arena.Rules.maxDropHeight = maximumHeight;

            var blocker = GameObject.CreatePrimitive(PrimitiveType.Cube);
            blocker.transform.position = route.end + Vector3.up * 0.3f;
            blocker.transform.localScale = Vector3.one * 0.6f;
            Physics.SyncTransforms();
            Require(!navigation.TrySafeDrop(route.start, route.end, outward, out _), "Reject occupied landing");
            blocker.transform.position = (route.start + route.end) * 0.5f + Vector3.up * 1.3f;
            blocker.transform.localScale = Vector3.one * 0.3f;
            Physics.SyncTransforms();
            Require(!navigation.TrySafeDrop(route.start, route.end, outward, out _), "Reject obstructed descent corridor");
            blocker.transform.position = route.end + new Vector3(0f, 0.4f, 0.55f);
            blocker.transform.localScale = new Vector3(0.2f, 0.8f, 0.2f);
            Physics.SyncTransforms();
            Require(!navigation.TrySafeDrop(route.start, route.end, outward, out _), "Reject insufficient body clearance");
            UnityEngine.Object.DestroyImmediate(blocker);
            arena.GroundCollider.enabled = false;
            Physics.SyncTransforms();
            Require(!navigation.TrySafeDrop(route.start, route.end, outward, out _), "Reject missing ground");
            arena.GroundCollider.enabled = true;
            Physics.SyncTransforms();
            var exits = new GameObject[3];
            var directions = new[] { Vector3.right, Vector3.forward, Vector3.back };
            for (var i = 0; i < exits.Length; i++)
            {
                exits[i] = GameObject.CreatePrimitive(PrimitiveType.Cube);
                exits[i].transform.position = route.end + directions[i] * 1.1f + Vector3.up * 0.5f;
                exits[i].transform.localScale = new Vector3(0.3f, 1f, 0.3f);
            }
            Physics.SyncTransforms();
            Require(!navigation.TrySafeDrop(route.start, route.end, outward, out _), "Reject landing without a clear exit");
            foreach (var exit in exits) UnityEngine.Object.DestroyImmediate(exit);
            Physics.SyncTransforms();
            Require(navigation.TrySafeDrop(route.start, new Vector3(5.8f, 0f, 0f), outward, out _),
                "Mud landing is allowed");

            var down = new UnityEngine.AI.NavMeshPath();
            var up = new UnityEngine.AI.NavMeshPath();
            var deck = new Vector3(0f, arena.Terrain.PlatformHeight + DogBody.StandHeight, 0f);
            var ground = new Vector3(4f, DogBody.StandHeight, 0f);
            Require(navigation.FindPath(deck, ground, down) && navigation.FindPath(ground, deck, up),
                "Deck and ground remain connected");
            Require(PathLength(up) > PathLength(down) + 3f, "Drop is one-way; ascent still uses a ramp");

            bodies[0].Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), 90f);
            bodies[1].Place(new Vector3(5f, 0f, 0f), 0f);
            arena.Dogs[0].ResetState(true);
            arena.Dogs[0].heuristic = HeuristicMode.Scripted;
            Physics.SyncTransforms();
            var actions = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            var landed = false;
            var maximumZ = 0f;
            for (var step = 0; step < 400; step++)
            {
                if (step % arena.Env.DecisionPeriod == 0) arena.Dogs[0].Heuristic(actions);
                arena.Dogs[0].OnActionReceived(actions);
                Physics.Simulate(0.02f);
                maximumZ = Mathf.Max(maximumZ, Mathf.Abs(bodies[0].Position.z));
                if (bodies[0].Position.x > 2.2f && bodies[0].Position.y < DogBody.StandHeight + 0.12f)
                {
                    landed = true;
                    break;
                }
            }
            Debug.Log($"Side drop end={bodies[0].Position}, maximumZ={maximumZ}");
            Require(landed && maximumZ < 1.5f, "Scripted dog walks off deck side and lands without using ramps");
            Advance(bodies[0], 60, 0f);
            Require(Mathf.Abs(bodies[0].Position.y - DogBody.StandHeight) < 0.03f,
                "Side drop settles at normal ground height");
            Require(Vector3.Angle(bodies[0].Torso.rotation * Vector3.up, Vector3.up) < 1f,
                "Side drop preserves upright body");

            arena.Rules.platformSideDrops = false;
            navigation.Rebuild(arena);
            Require(navigation.DropRoutes.Count == 0, "Side-drop toggle removes links");
            arena.Rules.platformSideDrops = true;
            navigation.Rebuild(arena);
            Require(navigation.DropRoutes.Count == 6, "Rebuild restores links without duplicates");
        }

        static float PathLength(UnityEngine.AI.NavMeshPath path)
        {
            var length = 0f;
            var corners = path.corners;
            for (var i = 1; i < corners.Length; i++) length += Vector3.Distance(corners[i - 1], corners[i]);
            return length;
        }

        static void CheckRunnerDecisions(TagArena arena, DogBody[] bodies)
        {
            var runner = arena.Dogs[0];
            runner.ResetState(false);
            runner.heuristic = HeuristicMode.Scripted;
            var route = arena.Navigation.DropRoutes[4];
            var position = route.end + Vector3.up * DogBody.StandHeight + Vector3.right * 0.4f;
            var goal = new Vector3(8.5f, DogBody.StandHeight, -8.5f);
            var path = new UnityEngine.AI.NavMeshPath();
            Require(arena.Navigation.FindPath(position, goal, path), "Runner continuation route exists");
            var heading = path.corners[1] - position;
            heading.y = 0f;
            bodies[0].Place(position - Vector3.up * DogBody.StandHeight,
                Mathf.Atan2(heading.x, heading.z) * Mathf.Rad2Deg);
            SetAgentField(runner, "m_EscapeTarget", goal);
            SetAgentField(runner, "m_HasEscapeTarget", true);
            SetAgentField(runner, "m_EscapeCountdown", 10f);
            var drop = (DogTagNavigation.DropTraversal)GetAgentField(runner, "m_DropTraversal");
            drop.active = true;
            drop.destination = route.end;
            drop.elapsed = 0.5f;
            var actions = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            Physics.SyncTransforms();
            runner.Heuristic(actions);
            Debug.Log($"Landing handoff: move={actions.ContinuousActions[0]}, turn={actions.ContinuousActions[1]}");
            Require(actions.ContinuousActions[0] > 0.5f && Mathf.Abs(actions.ContinuousActions[1]) < 0.5f,
                "Runner continues escape after landing instead of turning back to landing point");
            var landingStart = bodies[0].Position;
            var landingHeading = bodies[0].HeadingForward;
            DriveScripted(runner, 50, new Vector3(100f, 0f, 100f));
            Require(Vector3.Dot(bodies[0].Position - landingStart, landingHeading) > 1f,
                "Runner makes forward escape progress during first second after landing");

            bodies[0].Place(new Vector3(0f, 0f, -5.2f), 0f);
            runner.ResetState(false);
            var changes = 0;
            var previous = Vector3.zero;
            for (var decision = 0; decision < 60; decision++)
            {
                bodies[1].Place(new Vector3(decision % 2 == 0 ? -0.08f : 0.08f, 0f, -7f), 0f);
                Physics.SyncTransforms();
                runner.Heuristic(actions);
                var current = (Vector3)GetAgentField(runner, "m_EscapeTarget");
                if (decision > 0 && Vector3.Distance(current, previous) > 0.5f) changes++;
                previous = current;
            }
            Debug.Log($"Runner goal changes near ramp under tiny threat movement: {changes}");
            Require(changes <= 1, "Runner does not alternate escape goals for tiny threat movements at ramp entrance");

            bodies[0].Place(new Vector3(0f, 0f, -5.8f), 0f);
            bodies[1].Place(new Vector3(0f, 0f, -8f), 0f);
            runner.ResetState(false);
            SetAgentField(runner, "m_EscapeTarget", new Vector3(0f,
                arena.Terrain.PlatformHeight + DogBody.StandHeight, 0f));
            SetAgentField(runner, "m_HasEscapeTarget", true);
            SetAgentField(runner, "m_EscapeCountdown", 10f);
            Physics.SyncTransforms();
            var climbed = false;
            var slowSteps = 0;
            var maximumSlow = 0;
            var reversals = 0;
            for (var step = 0; step < 300; step++)
            {
                if (step % arena.Env.DecisionPeriod == 0) runner.Heuristic(actions);
                runner.OnActionReceived(actions);
                Physics.Simulate(0.02f);
                var velocity = bodies[0].Velocity;
                velocity.y = 0f;
                slowSteps = velocity.magnitude < 0.4f ? slowSteps + 1 : 0;
                maximumSlow = Mathf.Max(maximumSlow, slowSteps);
                if (velocity.z < -0.1f) reversals++;
                if (bodies[0].Position.y > arena.Terrain.PlatformHeight + DogBody.StandHeight - 0.1f &&
                    bodies[0].Position.z > -1.5f)
                {
                    climbed = true;
                    break;
                }
            }
            Debug.Log($"Runner ramp entry: climbed={climbed}, slowSteps={maximumSlow}, reversals={reversals}");
            Require(climbed && maximumSlow < 25 && reversals == 0,
                "Committed runner route climbs ramp without stopping or reversing at entrance");
        }

        static object GetAgentField(DogAgent agent, string name) => typeof(DogAgent)
            .GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            .GetValue(agent);

        static void SetAgentField(DogAgent agent, string name, object value) => typeof(DogAgent)
            .GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            .SetValue(agent, value);

        static void CheckRampCorners(TagArena arena, DogBody[] bodies)
        {
            var runner = arena.Dogs[0];
            var actions = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            bodies[1].Place(new Vector3(8f, 0f, 8f), 0f);
            for (var side = -1; side <= 1; side += 2)
            {
                for (var end = -1; end <= 1; end += 2)
                {
                    for (var reverse = 0; reverse < 2; reverse++)
                    {
                        var beside = new Vector3(side * 2.8f, 0f, 0f);
                        var beyond = new Vector3(0f, 0f, end * 6.4f);
                        var start = reverse == 0 ? beside : beyond;
                        var goal = (reverse == 0 ? beyond : beside) + Vector3.up * DogBody.StandHeight;
                        var heading = reverse == 0 ? Vector3.forward * end : Vector3.right * side;
                        bodies[0].Place(start, Mathf.Atan2(heading.x, heading.z) * Mathf.Rad2Deg);
                        runner.ResetState(false);
                        runner.heuristic = HeuristicMode.Scripted;
                        SetAgentField(runner, "m_EscapeTarget", goal);
                        SetAgentField(runner, "m_HasEscapeTarget", true);
                        SetAgentField(runner, "m_EscapeCountdown", 100f);
                        Physics.SyncTransforms();
                        var reached = false;
                        var stopped = 0;
                        var maximumStopped = 0;
                        var steps = 0;
                        for (; steps < 400; steps++)
                        {
                            if (steps % arena.Env.DecisionPeriod == 0) runner.Heuristic(actions);
                            runner.OnActionReceived(actions);
                            Physics.Simulate(0.02f);
                            var velocity = bodies[0].Velocity;
                            velocity.y = 0f;
                            stopped = steps > 15 && velocity.magnitude < 0.25f ? stopped + 1 : 0;
                            maximumStopped = Mathf.Max(maximumStopped, stopped);
                            if (Vector3.Distance(bodies[0].Position, goal) < 1f)
                            {
                                reached = true;
                                break;
                            }
                        }
                        Debug.Log($"Ramp corner side={side}, end={end}, reverse={reverse}: " +
                            $"reached={reached}, seconds={steps * 0.02f}, stopped={maximumStopped * 0.02f}, end={bodies[0].Position}");
                        Require(reached && maximumStopped < 20, "Continuous passage around ramp corner");
                    }
                }
            }
        }

        static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException("Terrain check failed: " + message);
            Debug.Log("PASS: " + message);
        }

        static void CheckTransitionMotion(TagArena arena, DogBody[] bodies)
        {
            var runner = arena.Dogs[0];
            var actions = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            bodies[1].Place(new Vector3(8f, 0f, 8f), 0f);
            var overshootPosition = new Vector3(3f, DogBody.StandHeight, 6f);
            var overshootGoal = new Vector3(0f, DogBody.StandHeight, 6.5f);
            var progress = new DogTagNavigation.RouteProgress
            {
                goal = overshootGoal,
                next = 1,
                corners = new[] { new Vector3(3f, 0f, 3f), new Vector3(3f, 0f, 4f),
                    new Vector3(0f, 0f, 6.5f) }
            };
            Require(arena.Navigation.Direction(overshootPosition, overshootGoal, new UnityEngine.AI.NavMeshPath(),
                new DogTagNavigation.DropTraversal(), progress, out var overshootDirection) &&
                Vector3.Dot(overshootDirection, overshootGoal - overshootPosition) > 0f,
                "Passed corner waypoint is skipped instead of pulling runner backwards");
            var badDrops = 0;
            for (var side = -1; side <= 1; side += 2)
            {
                bodies[0].Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), side * 90f);
                runner.ResetState(false);
                runner.heuristic = HeuristicMode.Scripted;
                SetAgentField(runner, "m_EscapeTarget", new Vector3(side * 6f, DogBody.StandHeight, 0f));
                SetAgentField(runner, "m_HasEscapeTarget", true);
                SetAgentField(runner, "m_EscapeCountdown", 100f);
                Physics.SyncTransforms();
                var minimum = float.PositiveInfinity;
                var landedStep = -1;
                var landing = Vector3.zero;
                var departure = 0f;
                for (var step = 0; step < 400; step++)
                {
                    if (step % arena.Env.DecisionPeriod == 0) runner.Heuristic(actions);
                    runner.OnActionReceived(actions);
                    Physics.Simulate(0.02f);
                    var drop = (DogTagNavigation.DropTraversal)GetAgentField(runner, "m_DropTraversal");
                    var velocity = bodies[0].Velocity;
                    velocity.y = 0f;
                    var foot = bodies[0].Position.y - DogBody.StandHeight;
                    if (drop.active && side * bodies[0].Position.x > arena.Terrain.PlatformWidth * 0.5f + 0.3f && foot < 1f)
                        minimum = Mathf.Min(minimum, velocity.magnitude);
                    if (landedStep < 0 && side * bodies[0].Position.x > 2.2f && foot < 0.04f)
                    {
                        landedStep = step;
                        landing = bodies[0].Position;
                    }
                    if (landedStep >= 0 && step - landedStep >= 40)
                    {
                        departure = Vector3.Distance(bodies[0].Position, landing);
                        break;
                    }
                }
                Debug.Log($"Drop continuity side={side}: minimum={minimum}, landingStep={landedStep}, departure0.8s={departure}");
                if (landedStep < 0 || float.IsPositiveInfinity(minimum) || minimum < 1.5f || departure < 1f) badDrops++;
            }
            var badEntries = 0;
            for (var side = -1; side <= 1; side += 2)
            {
                for (var end = -1; end <= 1; end += 2)
                {
                    foreach (var z in new[] { 3.6f, 4.2f, 4.6f, 4.8f })
                    {
                        bodies[0].Place(new Vector3(side * 2.5f, 0f, end * z), -side * 90f);
                        runner.ResetState(false);
                        SetAgentField(runner, "m_EscapeTarget", new Vector3(0f,
                            arena.Terrain.PlatformHeight + DogBody.StandHeight, 0f));
                        SetAgentField(runner, "m_HasEscapeTarget", true);
                        SetAgentField(runner, "m_EscapeCountdown", 100f);
                        Physics.SyncTransforms();
                        var slow = 0;
                        var longest = 0;
                        var climbed = false;
                        for (var step = 0; step < 400; step++)
                        {
                            if (step % arena.Env.DecisionPeriod == 0) runner.Heuristic(actions);
                            runner.OnActionReceived(actions);
                            Physics.Simulate(0.02f);
                            var velocity = bodies[0].Velocity;
                            velocity.y = 0f;
                            slow = step > 25 && velocity.magnitude < 0.3f ? slow + 1 : 0;
                            longest = Mathf.Max(longest, slow);
                            if (bodies[0].Position.y > arena.Terrain.PlatformHeight + DogBody.StandHeight - 0.1f &&
                                Mathf.Abs(bodies[0].Position.z) < arena.Terrain.DeckLength * 0.5f)
                            {
                                climbed = true;
                                break;
                            }
                        }
                        Debug.Log($"Corner ascent side={side}, end={end}, z={z}: climbed={climbed}, slow={longest * 0.02f}, pose={bodies[0].Position}");
                        if (!climbed || longest >= 38) badEntries++;
                    }
                }
            }
            Require(badDrops == 0, "Side drops preserve motion through landing and departure");
            Require(badEntries == 0, "Corner approaches enter ramps without sustained stalls");
            var autonomousFailures = 0;
            for (var side = -1; side <= 1; side += 2)
            {
                for (var end = -1; end <= 1; end += 2)
                {
                    foreach (var z in new[] { 3.6f, 4.2f, 4.6f, 4.8f })
                    {
                        bodies[0].Place(new Vector3(side * 2.5f, 0f, end * z), -side * 90f);
                        bodies[1].Place(new Vector3(side * 4.2f, 0f, end * z), -side * 90f);
                        runner.ResetState(false);
                        Physics.SyncTransforms();
                        var slow = 0;
                        var longest = 0;
                        for (var step = 0; step < 400; step++)
                        {
                            if (step % arena.Env.DecisionPeriod == 0) runner.Heuristic(actions);
                            runner.OnActionReceived(actions);
                            Physics.Simulate(0.02f);
                            var velocity = bodies[0].Velocity;
                            velocity.y = 0f;
                            var p = bodies[0].Position;
                            var nearEntrance = Mathf.Abs(p.x) < 3.2f && Mathf.Abs(p.z) > 3.2f && Mathf.Abs(p.z) < 5.8f;
                            slow = step > 25 && nearEntrance && velocity.magnitude < 0.3f ? slow + 1 : 0;
                            longest = Mathf.Max(longest, slow);
                        }
                        Debug.Log($"Autonomous corner side={side}, end={end}, z={z}: slow={longest * 0.02f}");
                        if (longest >= 38) autonomousFailures++;
                    }
                }
            }
            Require(autonomousFailures == 0, "Autonomous runner choices do not stall at ramp entrances");
        }

        static void CheckSprintDistance(TagArena arena, DogBody[] bodies)
        {
            var actions = new ActionBuffers(new ActionSegment<float>(new float[DogAgent.SteeringActionSize]), ActionSegment<int>.Empty);
            for (var index = 0; index < 2; index++)
            {
                var agent = arena.Dogs[index];
                foreach (var chaser in new[] { true, false })
                {
                    bodies[index].Place(new Vector3(-7f, 0f, -7f), 90f);
                    bodies[1 - index].Place(new Vector3(7f, 0f, -7f), 270f);
                    agent.ResetState(chaser);
                    agent.heuristic = HeuristicMode.Scripted;
                    SetAgentField(agent, "m_EscapeTarget", new Vector3(-1f, DogBody.StandHeight, -7f));
                    SetAgentField(agent, "m_HasEscapeTarget", true);
                    SetAgentField(agent, "m_EscapeCountdown", 100f);
                    Physics.SyncTransforms();
                    agent.Heuristic(actions);
                    Require(actions.ContinuousActions[2] > 0f,
                        $"Dog {index} can request sprint as {(chaser ? "chaser" : "runner")} at 14 m separation");
                    SetAgentField(agent, "<Stamina>k__BackingField", 0.2f);
                    agent.Heuristic(actions);
                    Require(actions.ContinuousActions[2] <= 0f, "Low-stamina scripted sprint restriction retained");
                    agent.ResetState(chaser);
                }
            }
        }
    }
}
