using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace DogTag.EditorTools
{
    public static class DogTagScenarioChecks
    {
        [MenuItem("DogTag/Check All Environments")]
        public static void RunAll()
        {
            Run();
            DogTagTerrainChecks.Run();
            DogTagObservationChecks.Run();
            Debug.Log("ALL_ENVIRONMENT_CHECKS_PASSED");
        }

        [MenuItem("DogTag/Check Test Environments")]
        public static void Run()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode)
                throw new InvalidOperationException("Stop Play mode before running scenario checks.");
            if (Application.isBatchMode) EditorSceneManager.OpenScene(DogTagMenu.ScenePath);
            var previous = SceneManager.GetActiveScene();
            if (string.IsNullOrEmpty(previous.path))
                throw new InvalidOperationException("Save the untitled scene before running scenario checks.");
            var scratch = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            try
            {
                var root = new GameObject("Scenario Check Settings");
                root.SetActive(false);
                var env = root.AddComponent<DogTagEnvironment>();
                env.rules.obstacleCount = 9;
                env.testSeed = 42;
                env.testObstacleCount = 4;
                var custom = env.ResolveRules(null);
                Require(custom.obstacleCount == 9 && custom.mudEnabled && custom.platformEnabled,
                    "Custom keeps existing terrain settings");
                foreach (var preset in new[] { TestEnvironment.Empty, TestEnvironment.Obstacles,
                    TestEnvironment.Mud, TestEnvironment.Platform })
                {
                    env.testEnvironment = preset;
                    env.testSeed = 42;
                    env.testChaser = TestChaser.FirstDog;
                    var arena = new GameObject("Scenario " + preset).AddComponent<TagArena>();
                    arena.BuildPreview(env);
                    var bodies = arena.GetComponentsInChildren<DogBody>();
                    for (var i = 0; i < 2; i++)
                    {
                        var holder = new GameObject("Inactive Scenario Agent " + i);
                        holder.transform.SetParent(arena.transform, false);
                        holder.SetActive(false);
                        var agent = holder.AddComponent<DogAgent>();
                        agent.Body = bodies[i];
                        agent.Arena = arena;
                        agent.Index = i;
                        arena.Dogs[i] = agent;
                    }
                    CheckProfile(arena, preset);
                    var preview = Snapshot(arena);
                    arena.ResetEpisode(false);
                    Same(preview, Snapshot(arena), "Preview matches episode start: " + preset);
                    Require(arena.Dogs[0].IsIt && !arena.Dogs[1].IsIt, "Selected starting chaser: " + preset);
                    bodies[0].Place(new Vector3(8f, 0f, 8f), 145f);
                    bodies[0].Torso.linearVelocity = Vector3.one;
                    arena.ResetEpisode(false);
                    Same(preview, Snapshot(arena), "Repeat restores identical layout/pose: " + preset);
                    Require(bodies[0].Velocity == Vector3.zero && arena.Dogs[0].Stamina == 1f,
                        "Repeat restores velocity and stamina: " + preset);
                    env.testSeed = 43;
                    arena.ResetEpisode(false);
                    Require(Different(preview, Snapshot(arena)), "Different seed changes case: " + preset);
                    env.testSeed = 42;
                    arena.ResetEpisode(false);
                    Same(preview, Snapshot(arena), "Original seed restores original case: " + preset);
                    env.testChaser = TestChaser.SecondDog;
                    arena.ResetEpisode(false);
                    Require(arena.ItIndex == 1 && arena.Dogs[1].IsIt, "Second dog can start as chaser: " + preset);
                    env.testChaser = TestChaser.FirstDog;
                    foreach (var other in new[] { TestEnvironment.Platform, TestEnvironment.Empty,
                        TestEnvironment.Mud, TestEnvironment.Obstacles, preset })
                    {
                        env.testEnvironment = other;
                        arena.ResetEpisode(false);
                        CheckProfile(arena, other);
                    }
                    Same(preview, Snapshot(arena), "Switching back restores original case: " + preset);
                    Require(env.rules.obstacleCount == 9 && env.rules.mudEnabled && env.rules.platformEnabled,
                        "Presets do not overwrite Custom rules");
                    UnityEngine.Object.DestroyImmediate(arena.gameObject);
                }
                env.testEnvironment = TestEnvironment.Custom;
                Require(env.ResolveRules(null).obstacleCount == 9, "Custom restored after preset switching");
                CheckAndrewLayout(env);
                env.controlMode = ControlMode.Joints;
                env.testEnvironment = TestEnvironment.Platform;
                var rejected = false;
                try { env.ResolveRules(null); }
                catch (InvalidOperationException) { rejected = true; }
                Require(rejected, "Unsupported Joints preset is rejected explicitly");
                Debug.Log("SCENARIO_CHECKS_PASSED");
            }
            finally
            {
                EditorSceneManager.CloseScene(scratch, true);
                SceneManager.SetActiveScene(previous);
            }
        }

        static void CheckProfile(TagArena arena, TestEnvironment preset)
        {
            var obstacles = preset == TestEnvironment.Empty ? 0 : 4;
            var mud = preset == TestEnvironment.Mud || preset == TestEnvironment.Platform;
            var platform = preset == TestEnvironment.Platform;
            Require(arena.CurrentTestEnvironment == preset && arena.Rules.obstacleCount == obstacles &&
                arena.Rules.mudEnabled == mud && arena.Rules.platformEnabled == platform,
                "Feature profile: " + preset);
            var count = 0;
            foreach (Transform child in arena.transform)
                if (child.name.StartsWith("Obstacle") && child.gameObject.activeSelf) count++;
            Require(count == obstacles, "Actual obstacle count: " + preset);
            Require(arena.Terrain.transform.Find("Mud").gameObject.activeSelf == mud &&
                arena.Terrain.transform.Find("Double Ramp Platform").gameObject.activeSelf == platform,
                "Actual terrain activation: " + preset);
        }

        static void CheckAndrewLayout(DogTagEnvironment env)
        {
            env.rules.andrewLayout = true;
            var arena = new GameObject("Andrew Merge Checks").AddComponent<TagArena>();
            arena.BuildPreview(env);
            var bodies = arena.GetComponentsInChildren<DogBody>();
            for (var i = 0; i < 2; i++)
            {
                arena.Dogs[i] = env.CreateDog(arena, i, arena.GroundCollider);
                arena.Dogs[i].Body.Torso.transform.SetParent(arena.transform, true);
                UnityEngine.Object.DestroyImmediate(bodies[i].gameObject);
            }
            arena.ResetEpisode(false);
            Require(arena.Rules.andrewLayout, "Custom preserves Andrew layout");
            var divider = arena.transform.Find("Andrew Interior Divider");
            var gate = divider.Find("Interior Gate Hinge").GetComponent<Rigidbody>();
            Require(divider.gameObject.activeSelf && arena.IsGateBody(gate), "Andrew pushable gate retained");
            Require(Mathf.Abs(arena.Terrain.PlatformCenter.x + 7.5f) < 0.001f &&
                Mathf.Abs(arena.Terrain.PlatformHeight - 1.1f) < 0.001f &&
                Mathf.Abs(arena.Terrain.DeckLength - 1.1f) < 0.001f,
                "Andrew side bridge dimensions retained");
            Physics.SyncTransforms();
            foreach (var side in new[] { -1f, 1f })
            {
                var origin = new Vector3(-7.5f, 3f, side * 1.85f);
                Require(Physics.Raycast(origin, Vector3.down, out var hit, 4f) &&
                    Mathf.Abs(hit.point.y - 0.55f) < 0.02f, "Andrew solid ramp joins deck and ground");
            }
            Require(arena.Dogs[0].Body.TorsoContact.Surfaces.Length == 4,
                "Ground contact tracks floor, deck and both ramps");
            foreach (var x in new[] { -4.8f, 4.8f })
                foreach (var z in new[] { -3.8f, 3.8f })
                    Require(arena.Terrain.IsMud(new Vector3(x, DogBody.StandHeight, z)),
                        "Andrew mud slows at " + x + ", " + z);
            foreach (var body in arena.GetComponentsInChildren<DogBody>())
            {
                var p = body.Position - arena.Center;
                Require(Mathf.Abs(p.z) > 0.69f && !arena.Terrain.BlocksPlacement(p, 0.6f),
                    "Andrew spawn avoids divider and terrain");
            }
            // The moving gate must block visibility and captures despite having a rigidbody.
            arena.Dogs[0].Body.Place(new Vector3(0f, 0f, -0.4f), 0f);
            arena.Dogs[1].Body.Place(new Vector3(0f, 0f, 0.4f), 180f);
            Physics.SyncTransforms();
            Require(!arena.Dogs[0].HasLineOfSight() && !arena.CanTag(arena.Dogs[0], arena.Dogs[1]),
                "Closed moving gate blocks visibility and tags");
            gate.transform.rotation = Quaternion.Euler(0f, 90f, 0f);
            Physics.SyncTransforms();
            Require(arena.Dogs[0].HasLineOfSight() && arena.CanTag(arena.Dogs[0], arena.Dogs[1]),
                "Open moving gate permits visibility and tags");
            arena.ResetEpisode(false);
            Require(Quaternion.Angle(gate.transform.rotation, arena.transform.rotation) < 0.001f,
                "Episode reset closes Andrew gate");
            env.testEnvironment = TestEnvironment.Platform;
            arena.ResetEpisode(false);
            Require(!arena.Rules.andrewLayout && !divider.gameObject.activeSelf &&
                arena.Terrain.PlatformCenter == arena.Center, "V2 preset excludes Andrew terrain");
            env.testEnvironment = TestEnvironment.Custom;
            arena.ResetEpisode(false);
            Require(arena.Rules.andrewLayout && divider.gameObject.activeSelf,
                "Switching back restores Andrew terrain");
            UnityEngine.Object.DestroyImmediate(arena.gameObject);
            env.rules.andrewLayout = false;
        }

        static float[] Snapshot(TagArena arena)
        {
            var values = new List<float> { (int)arena.CurrentTestEnvironment, arena.LayoutSeed, arena.ItIndex };
            foreach (Transform child in arena.transform)
            {
                if (!child.name.StartsWith("Obstacle")) continue;
                values.Add(child.gameObject.activeSelf ? 1f : 0f);
                if (!child.gameObject.activeSelf) continue;
                AddPose(values, child.localPosition, child.localRotation, child.localScale);
                values.Add(child.Find("Crate").gameObject.activeSelf ? 1f : 0f);
            }
            foreach (var body in arena.GetComponentsInChildren<DogBody>())
                AddPose(values, body.Position - arena.Center, body.Torso.rotation, Vector3.one);
            return values.ToArray();
        }

        static void AddPose(List<float> values, Vector3 position, Quaternion rotation, Vector3 scale)
        {
            values.AddRange(new[] { position.x, position.y, position.z, rotation.x, rotation.y,
                rotation.z, rotation.w, scale.x, scale.y, scale.z });
        }

        static bool Different(float[] a, float[] b)
        {
            if (a.Length != b.Length) return true;
            // Exclude metadata so the seed itself cannot make this test pass.
            for (var i = 3; i < a.Length; i++) if (Mathf.Abs(a[i] - b[i]) > 0.0001f) return true;
            return false;
        }

        static void Same(float[] expected, float[] actual, string message)
        {
            Require(expected.Length == actual.Length, message + " (length)");
            for (var i = 0; i < expected.Length; i++)
                if (Mathf.Abs(expected[i] - actual[i]) > 0.0001f)
                    throw new InvalidOperationException($"{message}: value {i}: {expected[i]} != {actual[i]}");
            Debug.Log("PASS: " + message);
        }

        static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException("Scenario check failed: " + message);
            Debug.Log("PASS: " + message);
        }
    }
}
