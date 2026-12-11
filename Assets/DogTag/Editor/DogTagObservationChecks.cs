using System;
using System.Collections.Generic;
using System.Reflection;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace DogTag.EditorTools
{
    public static class DogTagObservationChecks
    {
        [MenuItem("DogTag/Check Terrain Observations")]
        public static void Run()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode)
                throw new InvalidOperationException("Stop Play before checking observation formats.");
            if (Application.isBatchMode) EditorSceneManager.OpenScene(DogTagMenu.ScenePath);
            var previous = SceneManager.GetActiveScene();
            if (string.IsNullOrEmpty(previous.path))
                throw new InvalidOperationException("Save the untitled scene first.");
            var scratch = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            try
            {
                var root = new GameObject("Observation Checks");
                root.SetActive(false);
                var env = root.AddComponent<DogTagEnvironment>();
                Require(!env.includeTerrainObservations, "Default uses base observations with bite");
                env.rules.obstacleCount = 0;
                var arena = new GameObject("Observation Arena").AddComponent<TagArena>();
                arena.BuildPreview(env);
                foreach (var model in arena.GetComponentsInChildren<DogBody>()) model.gameObject.SetActive(false);
                arena.Dogs[0] = env.CreateDog(arena, 0, arena.GroundCollider);
                env.includeTerrainObservations = true;
                arena.Dogs[1] = env.CreateDog(arena, 1, arena.GroundCollider);
                var legacy = arena.Dogs[0];
                var extended = arena.Dogs[1];
                // Keep physics poses live without enabling Agent (which would start a trainer connection).
                legacy.Body.Torso.transform.SetParent(arena.transform, true);
                extended.Body.Torso.transform.SetParent(arena.transform, true);
                legacy.Body.ConfigureTerrainMovement(true);
                extended.Body.ConfigureTerrainMovement(true);
                legacy.ResetState(false);
                extended.ResetState(true);
                Require(!legacy.UsesTerrainObservations && extended.UsesTerrainObservations,
                    "Each dog captures its format at creation");
                Require(legacy.GetComponent<BehaviorParameters>().BrainParameters.VectorObservationSize == 38 &&
                    extended.GetComponent<BehaviorParameters>().BrainParameters.VectorObservationSize == 48,
                    "Behavior declarations match legacy and terrain sizes");
                legacy.Body.Place(new Vector3(-5.8f, 0f, 0f), 0f);
                extended.Body.Place(Vector3.zero, 90f);
                Physics.SyncTransforms();

                var oldValues = Capture(legacy);
                Require(oldValues.Length == 38 && oldValues[37] == 0f, "Base sends 38 values including inactive bite");
                legacy.ConfigureTerrainObservations(true);
                var newValues = Capture(legacy);
                Debug.Log($"Mud observation pose={legacy.Body.Position}, onMud={newValues[38]}, " +
                    $"distances={newValues[42]},{newValues[43]},{newValues[44]}");
                Require(newValues.Length == 48, "Terrain format sends exactly 48 values");
                for (var i = 0; i < oldValues.Length; i++)
                    Require(Mathf.Abs(oldValues[i] - newValues[i]) < 1e-6f, "Legacy prefix preserved at index " + i);
                Require(newValues[38] == 1f && newValues[42] == 0f && newValues[43] == 0f && newValues[44] == 0f,
                    "Inside mud reports slowdown and zero map distances");

                var values = Capture(extended);
                Near(values[38], 0f, "Dry ground reports no mud");
                Near(values[39], 0f, "Flat-ground elevation is zero");
                Near(values[43], 0.8f, "Forward mud entry is 4 m, normalized by 5 m");
                Near(values[42], 1f, "Left diagonal reports no mud in range");
                Require(values[45] == 0f && values[46] == 0f && values[47] == 1f,
                    "Without minecarts the handle direction is zero and its distance 1");
                Near(values[44], 1f, "Right diagonal reports no mud in range");
                extended.Body.Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), 90f);
                extended.Body.Torso.linearVelocity = Vector3.up * 4f;
                values = Capture(extended);
                Near(values[39], 0.06f, "Own deck elevation is 1.2 / 20");
                Near(values[40], -0.06f, "Lower opponent has negative relative elevation");
                Near(values[41], 0.5f, "Upward velocity is normalized by 8 m/s");
                Near(values[43], 0.8f, "Ground map query also works from deck elevation");
                extended.Body.Torso.linearVelocity = Vector3.down * 4f;
                Near(Capture(extended)[41], -0.5f, "Falling velocity is negative");
                extended.Body.Place(Vector3.zero, 90f);
                legacy.Body.Place(new Vector3(0f, arena.Terrain.PlatformHeight, 0f), 0f);
                Near(Capture(extended)[40], 0.06f, "Higher opponent has positive relative elevation");

                Near(arena.Terrain.DistanceToMud(Vector3.zero, Vector3.left, 5f), 4f, "Left mud query is symmetric");
                Near(arena.Terrain.DistanceToMud(new Vector3(-5.8f, 0f, -5f), Vector3.forward, 5f), 2.6f,
                    "Mud front boundary uses ellipse geometry");
                Near(arena.Terrain.DistanceToMud(Vector3.zero, Vector3.right, 2f), 2f, "Mud outside range is not reported");
                Near(arena.Terrain.DistanceToMud(Vector3.zero, Vector3.zero, 5f), 5f, "Zero direction is finite");
                arena.Terrain.Configure(20f, false, true);
                values = Capture(extended);
                Require(values[38] == 0f && values[42] == 1f && values[43] == 1f && values[44] == 1f,
                    "Disabled mud reports no patch");
                arena.Terrain.Configure(8f, true, true);
                Near(arena.Terrain.DistanceToMud(Vector3.zero, Vector3.right, 5f), 1.6f,
                    "Mud query follows resized arena");
                arena.Terrain.Configure(20f, true, true);
                arena.transform.position = new Vector3(60f, 3f, 60f);
                Near(arena.Terrain.DistanceToMud(arena.Center, Vector3.right, 5f), 4f,
                    "Mud query follows translated arena");
                env.includeTerrainObservations = false;
                Require(extended.UsesTerrainObservations && Capture(extended).Length == 48,
                    "Inspector changes do not alter an existing dog's schema");
                legacy.ConfigureTerrainObservations(false);
                Require(Capture(legacy).Length == 38 &&
                    legacy.GetComponent<BehaviorParameters>().BrainParameters.VectorObservationSize == 38,
                    "Explicit pre-enable configuration restores legacy format");
                Require(DogAgent.ObservationSize(ControlMode.Joints, true) == 73,
                    "Joints format includes bite in 73 values");
                Require(DogAgent.SteeringActionSize == 4, "All maps expose four steering actions");
                env.controlMode = ControlMode.Joints;
                var jointsArena = new GameObject("Joints Bite Contract").AddComponent<TagArena>();
                jointsArena.BuildPreview(env);
                foreach (var model in jointsArena.GetComponentsInChildren<DogBody>())
                    model.gameObject.SetActive(false);
                for (var i = 0; i < 2; i++)
                    jointsArena.Dogs[i] = env.CreateDog(jointsArena, i, jointsArena.GroundCollider);
                var joints = jointsArena.Dogs[0];
                var jointBehavior = joints.GetComponent<BehaviorParameters>();
                Require(Capture(joints).Length == 73 &&
                    jointBehavior.BrainParameters.VectorObservationSize == 73 &&
                    jointBehavior.BrainParameters.ActionSpec.NumContinuousActions == 22,
                    "Actual Joints sensor and behavior expose 73 observations and 22 actions");
                var jointActions = new float[22];
                jointActions[21] = 1f;
                joints.OnActionReceived(new Unity.MLAgents.Actuators.ActionBuffers(
                    new Unity.MLAgents.Actuators.ActionSegment<float>(jointActions),
                    Unity.MLAgents.Actuators.ActionSegment<int>.Empty));
                Require(!joints.Body.IsBiting && Capture(joints)[37] == 0f,
                    "Joints bite without a target is a no-op");
                UnityEngine.Object.DestroyImmediate(jointsArena.gameObject);
                Debug.Log("OBSERVATION_CHECKS_PASSED");
            }
            finally
            {
                EditorSceneManager.CloseScene(scratch, true);
                SceneManager.SetActiveScene(previous);
            }
        }

        internal static float[] Capture(DogAgent agent)
        {
            var sensor = new VectorSensor(DogAgent.ObservationSize(agent.Body.Mode, agent.UsesTerrainObservations));
            agent.CollectObservations(sensor);
            // Read before Write can silently pad or truncate a mismatched observation count.
            var observations = (IReadOnlyList<float>)typeof(VectorSensor)
                .GetMethod("GetObservations", BindingFlags.Instance | BindingFlags.NonPublic).Invoke(sensor, null);
            var result = new float[observations.Count];
            for (var i = 0; i < result.Length; i++)
            {
                result[i] = observations[i];
                if (float.IsNaN(result[i]) || float.IsInfinity(result[i]))
                    throw new InvalidOperationException("Non-finite observation at index " + i);
            }
            return result;
        }

        static void Near(float actual, float expected, string message) =>
            Require(Mathf.Abs(actual - expected) < 0.001f, message + $" (actual={actual}, expected={expected})");

        static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException("Observation check failed: " + message);
            Debug.Log("PASS: " + message);
        }
    }
}
