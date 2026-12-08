using System.Collections.Generic;
using Unity.MLAgents;
using UnityEngine;

namespace DogTag
{
    /// <summary>
    /// A fenced square of grass with two dogs and some obstacles. Runs the game every physics
    /// step: per-step rewards, tag detection, role swaps, falls and the time limit.
    ///
    /// Rewards are zero-sum between the two dogs:
    /// <list type="bullet">
    /// <item>tag: +tag_reward for the chaser, -tag_reward for the runner;</item>
    /// <item>every step: the runner gains survival_reward / steps per episode, the chaser loses it;</item>
    /// <item>every step: the chaser gains distance_reward × metres closed, the runner loses it;</item>
    /// <item>joints mode: -fall_penalty for a dog that falls over (not zero-sum).</item>
    /// </list>
    /// Runs after the Academy's FixedUpdate, so it judges the same state the agents observed.
    /// </summary>
    [DefaultExecutionOrder(100)]
    public class TagArena : MonoBehaviour
    {
        public const int MaxObstacles = 12;
        const float k_WallHeight = 1f;
        const float k_WallThickness = 0.4f;
        const float k_DividerThickness = 0.18f;
        const float k_BridgeHeight = 1.1f;
        const float k_BridgeHalfDeck = 0.55f;
        const float k_MudSpeedMultiplier = 0.55f;

        static readonly Color k_Grass = new Color(0.43f, 0.68f, 0.3f);
        static readonly Color k_GrassStripe = new Color(0.39f, 0.63f, 0.27f);
        static readonly Color k_Fence = new Color(0.93f, 0.89f, 0.8f);
        static readonly Color k_Post = new Color(0.55f, 0.36f, 0.22f);
        static readonly Color k_Crate = new Color(0.72f, 0.5f, 0.3f);
        static readonly Color k_CrateBand = new Color(0.5f, 0.33f, 0.18f);
        static readonly Color k_Bush = new Color(0.22f, 0.5f, 0.24f);
        static readonly Color k_BushLight = new Color(0.3f, 0.6f, 0.3f);
        static readonly Color k_Mud = new Color(0.30f, 0.18f, 0.11f);
        static readonly Color k_WetMud = new Color(0.43f, 0.29f, 0.19f);
        static readonly Color k_BridgeGray = new Color(0.32f, 0.37f, 0.40f);
        static readonly Color k_BridgeEdge = new Color(0.91f, 0.69f, 0.19f);

        public DogTagEnvironment Env { get; private set; }
        public int Index { get; private set; }
        public DogAgent[] Dogs { get; } = new DogAgent[2];
        public TagRules Rules { get; private set; }

        public Vector3 Center => transform.position;
        public float FloorY => transform.position.y;
        public float RayLength => Rules.arenaSize * 1.5f;
        public int ItIndex { get; private set; }
        public int EpisodeCount { get; private set; }
        public int EpisodeStep { get; private set; }
        public int MaxSteps { get; private set; } = 1;
        public float TimeLeftFraction => 1f - (float)EpisodeStep / MaxSteps;
        public float TimeLeftSeconds => (MaxSteps - EpisodeStep) * Time.fixedDeltaTime;

        /// <summary>Tags made by each dog since the start (for the HUD).</summary>
        public int[] Score { get; } = new int[2];

        class Obstacle
        {
            public Transform root;
            public Transform crate;
            public Transform bush;
            public BoxCollider crateCollider;
            public CapsuleCollider bushCollider;
            public float radius;
        }

        readonly Collider[] m_GroundColliders = new Collider[4];
        Transform m_Floor;
        readonly List<Transform> m_Stripes = new List<Transform>();
        readonly Transform[] m_Walls = new Transform[4];
        readonly Transform[] m_Posts = new Transform[4];
        readonly Transform[] m_DividerSpans = new Transform[2];
        readonly Transform[] m_BridgeRamps = new Transform[2];
        Transform m_BridgeDeck;
        float m_BridgeX;
        float m_BridgeHalfWidth;
        float m_BridgeRun;
        Rigidbody m_GateBody;
        HingeJoint m_GateJoint;
        Transform m_GateLeaf;
        Transform m_GateHingePost;
        Transform m_GateLatchPost;
        float m_GateWidth;
        readonly Transform[] m_MudPatches = new Transform[4];
        readonly Obstacle[] m_Obstacles = new Obstacle[MaxObstacles];
        readonly bool[] m_Fallen = new bool[2];
        System.Random m_Random;
        float m_BuiltSize = -1f;
        float m_PreviousDistance;
        bool m_Active;

        public void Build(DogTagEnvironment env, int index, int seed)
        {
            BuildScenery(env, index, seed);
            for (var i = 0; i < 2; i++)
            {
                Dogs[i] = env.CreateDog(this, i, m_GroundColliders);
            }
            Dogs[0].Body.LookTarget = Dogs[1].Body.Torso.transform;
            Dogs[1].Body.LookTarget = Dogs[0].Body.Torso.transform;
            // Activating an agent registers it with the Academy (which connects to Python).
            Dogs[0].gameObject.SetActive(true);
            Dogs[1].gameObject.SetActive(true);
            ResetEpisode(false);
        }

        /// <summary>Edit-mode preview: the arena, a sample obstacle layout and the two dog models
        /// facing each other. The caller strips the physics components afterwards.</summary>
        public void BuildPreview(DogTagEnvironment env)
        {
            BuildScenery(env, 0, 1);
            var placed = PlaceObstacles();
            var half = Rules.arenaSize * 0.5f;
            var spawn0 = SpawnPoint(placed, half, null, 0f);
            var spawn1 = SpawnPoint(placed, half, spawn0, Mathf.Min(0.25f * Rules.arenaSize, 5f));
            var spawns = new[] { spawn0, spawn1 };
            for (var i = 0; i < 2; i++)
            {
                var dog = new GameObject(env.dogs[i].name);
                dog.transform.SetParent(transform, false);
                var body = dog.AddComponent<DogBody>();
                body.Build(ControlMode.Steering, env.dogs[i], null, FloorY);
                var toOther = spawns[1 - i] - spawns[i];
                body.Place(transform.TransformPoint(spawns[i]), Mathf.Atan2(toOther.x, toOther.z) * Mathf.Rad2Deg);
                body.SetRole(i == 0, false);
            }
        }

        void BuildScenery(DogTagEnvironment env, int index, int seed)
        {
            Env = env;
            Index = index;
            Rules = env.rules.WithOverrides(null);
            m_Random = new System.Random(seed >= 0 ? seed * 7919 + index : System.Environment.TickCount + index * 7919);

            var floorMaterial = new PhysicsMaterial("Grass")
            {
                dynamicFriction = 0.8f,
                staticFriction = 0.9f,
                frictionCombine = PhysicsMaterialCombine.Average
            };
            var fenceMaterial = new PhysicsMaterial("Fence")
            {
                dynamicFriction = 0f,
                staticFriction = 0f,
                frictionCombine = PhysicsMaterialCombine.Minimum
            };

            m_Floor = Shapes.Part(PrimitiveType.Cube, transform, "Floor", Vector3.zero, Vector3.zero, Vector3.one, k_Grass);
            var floorCollider = m_Floor.gameObject.AddComponent<BoxCollider>();
            floorCollider.sharedMaterial = floorMaterial;
            m_GroundColliders[0] = floorCollider;

            m_BridgeDeck = BuildBridgePart("Bridge Deck", floorMaterial);
            m_GroundColliders[1] = m_BridgeDeck.GetComponent<BoxCollider>();
            for (var i = 0; i < m_BridgeRamps.Length; i++)
            {
                m_BridgeRamps[i] = BuildBridgePart(i == 0 ? "Bridge South Ramp" : "Bridge North Ramp", floorMaterial);
                m_GroundColliders[i + 2] = m_BridgeRamps[i].GetComponent<BoxCollider>();
            }

            for (var i = 0; i < 4; i++)
            {
                m_Walls[i] = Shapes.Part(PrimitiveType.Cube, transform, "Fence" + i, Vector3.zero, Vector3.zero, Vector3.one, k_Fence);
                m_Walls[i].gameObject.AddComponent<BoxCollider>().sharedMaterial = fenceMaterial;
                m_Posts[i] = Shapes.Part(PrimitiveType.Cylinder, transform, "Post" + i, Vector3.zero, Vector3.zero, new Vector3(0.6f, 0.65f, 0.6f), k_Post);
            }

            var gateHinge = Shapes.Pivot(transform, "Interior Gate Hinge", Vector3.zero);
            m_GateLeaf = Shapes.Part(PrimitiveType.Cube, gateHinge, "Gate Leaf", Vector3.zero,
                Vector3.zero, Vector3.one, k_Crate);
            m_GateLeaf.gameObject.AddComponent<BoxCollider>().sharedMaterial = fenceMaterial;
            m_GateBody = gateHinge.gameObject.AddComponent<Rigidbody>();
            m_GateBody.mass = 2f;
            m_GateBody.useGravity = false;
            m_GateBody.angularDamping = 2f;
            m_GateBody.interpolation = RigidbodyInterpolation.Interpolate;
            m_GateBody.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
            m_GateJoint = gateHinge.gameObject.AddComponent<HingeJoint>();
            m_GateJoint.axis = Vector3.up;
            m_GateJoint.autoConfigureConnectedAnchor = false;
            m_GateJoint.limits = new JointLimits { min = -100f, max = 100f };
            m_GateJoint.useLimits = true;

            m_GateHingePost = Shapes.Part(PrimitiveType.Cube, transform, "Gate Hinge Post", Vector3.zero,
                Vector3.zero, new Vector3(0.25f, 1.1f, 0.25f), k_Post);
            m_GateHingePost.gameObject.AddComponent<BoxCollider>().sharedMaterial = fenceMaterial;
            m_GateLatchPost = Shapes.Part(PrimitiveType.Cube, transform, "Gate Latch Post", Vector3.zero,
                Vector3.zero, new Vector3(0.25f, 1.1f, 0.25f), k_Post);
            m_GateLatchPost.gameObject.AddComponent<BoxCollider>().sharedMaterial = fenceMaterial;
            for (var i = 0; i < m_DividerSpans.Length; i++)
            {
                var span = Shapes.Part(PrimitiveType.Cube, transform, "Interior Fence " + (i + 1),
                    Vector3.zero, Vector3.zero, Vector3.one, k_Crate);
                span.gameObject.AddComponent<BoxCollider>().sharedMaterial = fenceMaterial;
                m_DividerSpans[i] = span;
            }

            for (var i = 0; i < MaxObstacles; i++)
            {
                var o = new Obstacle { root = Shapes.Pivot(transform, "Obstacle" + i, Vector3.zero) };
                o.crate = Shapes.Pivot(o.root, "Crate", Vector3.zero);
                Shapes.Part(PrimitiveType.Cube, o.crate, "Box", new Vector3(0f, 0.5f, 0f), Vector3.zero, Vector3.one, k_Crate);
                Shapes.Part(PrimitiveType.Cube, o.crate, "Band", new Vector3(0f, 0.5f, 0f), Vector3.zero, new Vector3(1.02f, 0.18f, 1.02f), k_CrateBand);
                o.crateCollider = o.crate.gameObject.AddComponent<BoxCollider>();
                o.crateCollider.center = new Vector3(0f, 0.5f, 0f);
                o.crateCollider.sharedMaterial = fenceMaterial;

                o.bush = Shapes.Pivot(o.root, "Bush", Vector3.zero);
                Shapes.Part(PrimitiveType.Sphere, o.bush, "Leaves", new Vector3(0f, 0.5f, 0f), Vector3.zero, new Vector3(2f, 1.25f, 2f), k_Bush);
                Shapes.Part(PrimitiveType.Sphere, o.bush, "LeavesTop", new Vector3(0.25f, 0.9f, -0.15f), Vector3.zero, new Vector3(1.2f, 0.9f, 1.2f), k_BushLight);
                Shapes.Part(PrimitiveType.Sphere, o.bush, "LeavesSide", new Vector3(-0.45f, 0.6f, 0.3f), Vector3.zero, new Vector3(1.1f, 0.85f, 1.1f), k_BushLight);
                o.bushCollider = o.bush.gameObject.AddComponent<CapsuleCollider>();
                o.bushCollider.center = new Vector3(0f, 0.6f, 0f);
                o.bushCollider.radius = 1f;
                o.bushCollider.height = 2.4f;
                o.bushCollider.sharedMaterial = fenceMaterial;
                o.root.gameObject.SetActive(false);
                m_Obstacles[i] = o;
            }

            for (var i = 0; i < m_MudPatches.Length; i++)
            {
                var patch = Shapes.Pivot(transform, "Mud Patch " + (i + 1), Vector3.zero);
                Shapes.Part(PrimitiveType.Sphere, patch, "Mud", Vector3.zero, Vector3.zero,
                    new Vector3(1f, 0.04f, 1f), k_Mud, false);
                Shapes.Part(PrimitiveType.Sphere, patch, "Wet Surface", new Vector3(0.07f, 0.01f, -0.06f),
                    Vector3.zero, new Vector3(0.65f, 0.04f, 0.72f), k_WetMud, false);
                m_MudPatches[i] = patch;
            }

            BuildGround(Rules.arenaSize);
        }

        Transform BuildBridgePart(string partName, PhysicsMaterial material)
        {
            var part = Shapes.Part(PrimitiveType.Cube, transform, partName, Vector3.zero, Vector3.zero,
                Vector3.one, k_BridgeGray);
            part.gameObject.AddComponent<BoxCollider>().sharedMaterial = material;
            for (var side = -1; side <= 1; side += 2)
            {
                Shapes.Part(PrimitiveType.Cube, part, "Yellow Edge", new Vector3(side * 0.46f, 0.502f, 0f),
                    Vector3.zero, new Vector3(0.035f, 0.004f, 1f), k_BridgeEdge, false);
            }
            return part;
        }

        void LayoutBridge(float size)
        {
            m_BridgeX = -size * 0.375f;
            m_BridgeHalfWidth = Mathf.Min(size * 0.055f, 1.1f);
            m_BridgeRun = Mathf.Min(size * 0.30f, 2.6f);
            var width = 2f * m_BridgeHalfWidth;
            m_BridgeDeck.localPosition = new Vector3(m_BridgeX, k_BridgeHeight * 0.5f, 0f);
            m_BridgeDeck.localScale = new Vector3(width, k_BridgeHeight, 2f * k_BridgeHalfDeck);
            var slope = Mathf.Atan2(k_BridgeHeight, m_BridgeRun);
            var length = new Vector2(m_BridgeRun, k_BridgeHeight).magnitude;
            const float rampThickness = 0.24f;
            for (var i = 0; i < m_BridgeRamps.Length; i++)
            {
                var side = i == 0 ? -1f : 1f;
                var ramp = m_BridgeRamps[i];
                ramp.localRotation = Quaternion.Euler(side * slope * Mathf.Rad2Deg, 0f, 0f);
                var surfaceCenter = new Vector3(m_BridgeX, k_BridgeHeight * 0.5f,
                    side * (k_BridgeHalfDeck + m_BridgeRun * 0.5f));
                ramp.localPosition = surfaceCenter - ramp.localRotation * Vector3.up * (rampThickness * 0.5f);
                ramp.localScale = new Vector3(width, rampThickness, length);
            }
        }

        bool OverlapsBridge(Vector3 local, float clearance)
        {
            return Mathf.Abs(local.x - m_BridgeX) <= m_BridgeHalfWidth + clearance &&
                Mathf.Abs(local.z) <= k_BridgeHalfDeck + m_BridgeRun + clearance;
        }

        public float GroundHeight(Vector3 position)
        {
            var local = transform.InverseTransformPoint(position);
            if (!OverlapsBridge(local, 0f))
            {
                return FloorY;
            }
            var descent = (Mathf.Abs(local.z) - k_BridgeHalfDeck) / m_BridgeRun;
            return FloorY + k_BridgeHeight * (1f - Mathf.Clamp01(descent));
        }

        /// <summary>Resizes the floor and fences to a square of side <paramref name="size"/>.</summary>
        void BuildGround(float size)
        {
            m_BuiltSize = size;
            var half = size * 0.5f;
            m_GateWidth = Mathf.Min(size * 0.21f, 4.2f);
            LayoutBridge(size);
            m_GateHingePost.localPosition = new Vector3(-m_GateWidth * 0.5f, 0.55f, 0f);
            m_GateJoint.connectedAnchor = transform.TransformPoint(Vector3.left * (m_GateWidth * 0.5f));
            m_GateLeaf.localPosition = new Vector3(m_GateWidth * 0.5f, 0.48f, 0f);
            m_GateLeaf.localScale = new Vector3(m_GateWidth - 0.48f, 0.8f, k_DividerThickness);
            m_GateLatchPost.localPosition = new Vector3(m_GateWidth * 0.5f, 0.55f, 0f);
            var spanLength = half - m_GateWidth * 0.5f;
            for (var i = 0; i < m_DividerSpans.Length; i++)
            {
                var side = i == 0 ? -1f : 1f;
                m_DividerSpans[i].localPosition = new Vector3(side * (half - spanLength * 0.5f), 0.48f, 0f);
                m_DividerSpans[i].localScale = new Vector3(spanLength, 0.8f, k_DividerThickness);
            }
            ResetGate();
            var mudDiameter = Mathf.Min(size * 0.20f, 4f);
            for (var i = 0; i < m_MudPatches.Length; i++)
            {
                var xSide = i % 2 == 0 ? -1f : 1f;
                var zSide = i == 0 || i == 3 ? -1f : 1f;
                m_MudPatches[i].localPosition = new Vector3(xSide * size * 0.24f, 0.015f, zSide * size * 0.19f);
                m_MudPatches[i].localScale = new Vector3(mudDiameter, 1f, mudDiameter);
            }
            m_Floor.localScale = new Vector3(size + 2f * k_WallThickness, 1f, size + 2f * k_WallThickness);
            m_Floor.localPosition = new Vector3(0f, -0.5f, 0f);

            // Mown stripes, visual only.
            foreach (var stripe in m_Stripes)
            {
                Destroy(stripe.gameObject);
            }
            m_Stripes.Clear();
            var stripeCount = Mathf.Max(1, Mathf.RoundToInt(size / 2.5f));
            var width = size / stripeCount;
            for (var i = 1; i < stripeCount; i += 2)
            {
                var x = -half + (i + 0.5f) * width;
                m_Stripes.Add(Shapes.Part(PrimitiveType.Cube, transform, "Stripe", new Vector3(x, 0.0005f, 0f), Vector3.zero, new Vector3(width, 0.001f, size), k_GrassStripe, false));
            }

            var offset = half + k_WallThickness * 0.5f;
            var length = size + 2f * k_WallThickness;
            m_Walls[0].localPosition = new Vector3(0f, k_WallHeight * 0.5f, offset);
            m_Walls[1].localPosition = new Vector3(0f, k_WallHeight * 0.5f, -offset);
            m_Walls[2].localPosition = new Vector3(offset, k_WallHeight * 0.5f, 0f);
            m_Walls[3].localPosition = new Vector3(-offset, k_WallHeight * 0.5f, 0f);
            m_Walls[0].localScale = m_Walls[1].localScale = new Vector3(length, k_WallHeight, k_WallThickness);
            m_Walls[2].localScale = m_Walls[3].localScale = new Vector3(k_WallThickness, k_WallHeight, length);
            for (var i = 0; i < 4; i++)
            {
                m_Posts[i].localPosition = new Vector3(i < 2 ? -offset : offset, 0.65f, i % 2 == 0 ? -offset : offset);
            }
        }

        bool NearDivider(Vector3 local, float clearance)
        {
            if (Mathf.Abs(local.z) <= k_DividerThickness * 0.5f + clearance)
            {
                return true;
            }
            // Reserve the swept area, including the extra 10 degrees past perpendicular.
            var offset = new Vector2(local.x + m_GateWidth * 0.5f, local.z);
            var radius = m_GateWidth + clearance;
            return offset.x >= -m_GateWidth * 0.18f - clearance && offset.sqrMagnitude <= radius * radius;
        }

        void ResetGate()
        {
            if (!Application.isPlaying)
            {
                m_GateBody.transform.SetPositionAndRotation(m_GateJoint.connectedAnchor, transform.rotation);
                return;
            }
            m_GateBody.position = m_GateJoint.connectedAnchor;
            m_GateBody.rotation = transform.rotation;
            m_GateBody.linearVelocity = Vector3.zero;
            m_GateBody.angularVelocity = Vector3.zero;
        }

        public bool IsGateBody(Rigidbody body) => body == m_GateBody;

        float Range(float min, float max) => min + (float)m_Random.NextDouble() * (max - min);

        bool OverlapsMud(Vector3 local, float clearance)
        {
            foreach (var patch in m_MudPatches)
            {
                var offset = local - patch.localPosition;
                offset.y = 0f;
                var radius = patch.localScale.x * 0.5f + clearance;
                if (offset.sqrMagnitude <= radius * radius)
                {
                    return true;
                }
            }
            return false;
        }

        public float GroundSpeedMultiplier(Vector3 position)
        {
            return GroundHeight(position) <= FloorY &&
                OverlapsMud(transform.InverseTransformPoint(position), 0f) ? k_MudSpeedMultiplier : 1f;
        }

        /// <summary>Starts a new episode. <paramref name="forced"/> is true for resets requested
        /// by Python (or the first one), which may reseed the arena.</summary>
        public void ResetEpisode(bool forced)
        {
            var parameters = Academy.IsInitialized ? Academy.Instance.EnvironmentParameters : null;
            Rules = Env.rules.WithOverrides(parameters);
            if (forced && parameters != null)
            {
                var seed = Mathf.RoundToInt(parameters.GetWithDefault("seed", -1f));
                if (seed >= 0)
                {
                    m_Random = new System.Random(seed * 7919 + Index);
                }
            }
            if (Mathf.Abs(Rules.arenaSize - m_BuiltSize) > 1e-3f)
            {
                BuildGround(Rules.arenaSize);
            }
            else
            {
                ResetGate();
            }

            var half = Rules.arenaSize * 0.5f;
            var placed = PlaceObstacles();
            var minSeparation = Mathf.Min(0.4f * Rules.arenaSize, 8f);
            var spawn0 = SpawnPoint(placed, half, null, 0f);
            var spawn1 = SpawnPoint(placed, half, spawn0, minSeparation);
            Dogs[0].Body.Place(transform.TransformPoint(spawn0), Range(0f, 360f));
            Dogs[1].Body.Place(transform.TransformPoint(spawn1), Range(0f, 360f));

            ItIndex = Rules.randomizeIt ? m_Random.Next(2) : EpisodeCount % 2;
            for (var i = 0; i < 2; i++)
            {
                Dogs[i].ResetState(i == ItIndex);
                Dogs[i].Body.uprightAssist = Rules.uprightAssist;
                m_Fallen[i] = false;
            }
            EpisodeStep = 0;
            MaxSteps = Mathf.Max(1, Mathf.RoundToInt(Rules.episodeSeconds / Time.fixedDeltaTime));
            m_PreviousDistance = Distance();
            EpisodeCount++;
            m_Active = true;
        }

        /// <summary>Scatters <see cref="TagRules.obstacleCount"/> crates and bushes, keeping gaps a dog
        /// fits through. Returns their positions (arena space) and radii.</summary>
        List<(Vector3 position, float radius)> PlaceObstacles()
        {
            var half = Rules.arenaSize * 0.5f;
            var placed = new List<(Vector3 position, float radius)>();
            for (var i = 0; i < MaxObstacles; i++)
            {
                var o = m_Obstacles[i];
                o.root.gameObject.SetActive(false);
                if (i >= Rules.obstacleCount)
                {
                    continue;
                }
                var isCrate = m_Random.NextDouble() < 0.5;
                Vector3 scale;
                if (isCrate)
                {
                    scale = new Vector3(Range(0.8f, 2f), Range(0.8f, 1.2f), Range(0.8f, 2f));
                    o.radius = 0.5f * new Vector2(scale.x, scale.z).magnitude;
                }
                else
                {
                    var r = Range(0.5f, 0.9f);
                    scale = new Vector3(r, Range(0.85f, 1.1f), r);
                    o.radius = r;
                }
                var margin = o.radius + 1.2f;
                if (margin >= half)
                {
                    continue;
                }
                for (var attempt = 0; attempt < 30; attempt++)
                {
                    var p = new Vector3(Range(-half + margin, half - margin), 0f, Range(-half + margin, half - margin));
                    if (!OverlapsMud(p, o.radius + 0.3f) &&
                        !NearDivider(p, o.radius + 0.2f) && !OverlapsBridge(p, o.radius + 0.35f) &&
                        placed.TrueForAll(q => (q.position - p).magnitude > q.radius + o.radius + 1.3f))
                    {
                        placed.Add((p, o.radius));
                        o.crate.gameObject.SetActive(isCrate);
                        o.bush.gameObject.SetActive(!isCrate);
                        o.root.localPosition = p;
                        o.root.localRotation = Quaternion.Euler(0f, Range(0f, 360f), 0f);
                        o.root.localScale = scale;
                        o.root.gameObject.SetActive(true);
                        break;
                    }
                }
            }
            return placed;
        }

        Vector3 SpawnPoint(List<(Vector3 position, float radius)> obstacles, float half, Vector3? other, float minSeparation)
        {
            var margin = 1f;
            var best = Vector3.zero;
            var bestScore = float.NegativeInfinity;
            for (var attempt = 0; attempt < 60; attempt++)
            {
                var p = new Vector3(Range(-half + margin, half - margin), 0f, Range(-half + margin, half - margin));
                if (OverlapsMud(p, 0.6f) || NearDivider(p, 0.6f) || OverlapsBridge(p, 0.6f) ||
                    !obstacles.TrueForAll(q => (q.position - p).magnitude > q.radius + 0.9f))
                {
                    continue;
                }
                var separation = other.HasValue ? (other.Value - p).magnitude : float.PositiveInfinity;
                if (separation >= minSeparation)
                {
                    return p;
                }
                if (separation > bestScore)
                {
                    bestScore = separation;
                    best = p;
                }
            }
            return best;
        }

        float Distance()
        {
            var d = Dogs[0].Body.Position - Dogs[1].Body.Position;
            d.y = 0f;
            return d.magnitude;
        }

        bool DividerBlocksTag(Vector3 from, Vector3 to, float distance)
        {
            if (distance < 1e-3f)
            {
                return false;
            }
            var ray = new Ray(from, to - from);
            foreach (var span in m_DividerSpans)
            {
                if (span.GetComponent<BoxCollider>().Raycast(ray, out _, distance))
                {
                    return true;
                }
            }
            return m_GateLeaf.GetComponent<BoxCollider>().Raycast(ray, out _, distance);
        }

        void FixedUpdate()
        {
            if (!m_Active)
            {
                return;
            }
            var dt = Time.fixedDeltaTime;
            EpisodeStep++;
            foreach (var dog in Dogs)
            {
                dog.Body.FollowGround(GroundHeight(dog.Body.Position));
                dog.FrozenTime = Mathf.Max(0f, dog.FrozenTime - dt);
                dog.Body.SetRole(dog.IsIt, dog.FrozenTime > 0f);
                if (dog.Body.Mode == ControlMode.Joints && GroundSpeedMultiplier(dog.Body.Position) < 1f)
                {
                    dog.Body.ApplyMudDrag(dt);
                }
            }
            var it = Dogs[ItIndex];
            var runner = Dogs[1 - ItIndex];
            var seconds = EpisodeStep * dt;

            var survival = Rules.survivalReward / MaxSteps;
            runner.AddReward(survival);
            it.AddReward(-survival);

            var distance = Distance();
            var closed = m_PreviousDistance - distance;
            m_PreviousDistance = distance;
            if (Rules.distanceReward != 0f)
            {
                it.AddReward(Rules.distanceReward * closed);
                runner.AddReward(-Rules.distanceReward * closed);
            }

            for (var i = 0; i < 2; i++)
            {
                var body = Dogs[i].Body;
                var local = body.Position - Center;
                var half = Rules.arenaSize * 0.5f + 2f;
                if (local.y < -2f || Mathf.Abs(local.x) > half || Mathf.Abs(local.z) > half)
                {
                    Env.Events.Send(DogTagEventChannel.Event.OutOfBounds, Index, i, seconds);
                    Finish(true);
                    return;
                }
                var fallen = body.IsFallen;
                if (fallen && !m_Fallen[i])
                {
                    Dogs[i].AddReward(-Rules.fallPenalty);
                    Env.Events.Send(DogTagEventChannel.Event.Fall, Index, i, seconds);
                    if (Rules.endOnFall)
                    {
                        Finish(false);
                        return;
                    }
                }
                m_Fallen[i] = fallen;
            }

            var tagDistance = Vector3.Distance(it.Body.Position, runner.Body.Position);
            if (tagDistance < Rules.tagRange && it.FrozenTime <= 0f &&
                !DividerBlocksTag(it.Body.Position, runner.Body.Position, tagDistance))
            {
                it.AddReward(Rules.tagReward);
                runner.AddReward(-Rules.tagReward);
                Score[ItIndex]++;
                Env.Events.Send(DogTagEventChannel.Event.Tag, Index, ItIndex, seconds);
                if (Rules.tagEndsEpisode)
                {
                    Finish(false);
                    return;
                }
                // Roles swap; the new chaser counts to itself before it may move.
                ItIndex = 1 - ItIndex;
                runner.SetIt(true, Mathf.Max(0.5f, Rules.tagCooldown));
                it.SetIt(false, 0f);
            }

            if (EpisodeStep >= MaxSteps)
            {
                Env.Events.Send(DogTagEventChannel.Event.Timeout, Index, -1, seconds);
                Finish(true);
            }
        }

        /// <summary>Ends the episode for both dogs and starts the next one.
        /// <paramref name="interrupted"/> marks a time-out (truncation) rather than a terminal state.</summary>
        void Finish(bool interrupted)
        {
            foreach (var dog in Dogs)
            {
                if (interrupted)
                {
                    dog.EpisodeInterrupted();
                }
                else
                {
                    dog.EndEpisode();
                }
            }
            ResetEpisode(false);
        }

        void OnDrawGizmos()
        {
            var size = Rules != null ? Rules.arenaSize : (Env != null ? Env.rules.arenaSize : 20f);
            Gizmos.color = new Color(0.4f, 0.8f, 0.4f);
            Gizmos.DrawWireCube(transform.position + Vector3.up * 0.5f, new Vector3(size, 1f, size));
        }
    }
}
