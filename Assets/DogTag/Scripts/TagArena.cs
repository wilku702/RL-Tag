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

        static readonly Color k_Grass = new Color(0.43f, 0.68f, 0.3f);
        static readonly Color k_GrassStripe = new Color(0.39f, 0.63f, 0.27f);
        static readonly Color k_Fence = new Color(0.93f, 0.89f, 0.8f);
        static readonly Color k_Post = new Color(0.55f, 0.36f, 0.22f);
        static readonly Color k_Crate = new Color(0.72f, 0.5f, 0.3f);
        static readonly Color k_CrateBand = new Color(0.5f, 0.33f, 0.18f);
        static readonly Color k_Bush = new Color(0.22f, 0.5f, 0.24f);
        static readonly Color k_BushLight = new Color(0.3f, 0.6f, 0.3f);

        public DogTagEnvironment Env { get; private set; }
        public int Index { get; private set; }
        public DogAgent[] Dogs { get; } = new DogAgent[2];
        public TagRules Rules { get; private set; }
        public TestEnvironment CurrentTestEnvironment { get; private set; }
        public int LayoutSeed { get; private set; }
        public DogTagTerrain Terrain { get; private set; }
        public DogTagNavigation Navigation { get; private set; }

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
            public Transform treeVisual;
            public Transform bushVisual;
            public BoxCollider crateCollider;
            public CapsuleCollider bushCollider;
            public float radius;
        }

        Collider m_FloorCollider;
        public Collider GroundCollider => m_FloorCollider;
        public Collider[] GroundSurfaces
        {
            get
            {
                var surfaces = new List<Collider> { m_FloorCollider };
                surfaces.AddRange(Terrain.GroundSurfaces);
                return surfaces.ToArray();
            }
        }
        Transform m_Floor;
        readonly List<Transform> m_Stripes = new List<Transform>();
        readonly Transform[] m_Walls = new Transform[4];
        readonly Transform[] m_Posts = new Transform[4];
        readonly Obstacle[] m_Obstacles = new Obstacle[MaxObstacles];
        static readonly Vector3[] k_RailYardObstacleSlots =
        {
            new Vector3(-.13f, 0f, -.19f), new Vector3(.13f, 0f, .19f),
            new Vector3(-.12f, 0f, -.04f), new Vector3(.12f, 0f, .04f)
        };
        // Closed Yards: the open cross between the four rooms, clear of the tracks and bridges.
        static readonly Vector3[] k_ClosedYardObstacleSlots =
        {
            new Vector3(0f, 0f, -.19f), new Vector3(0f, 0f, .19f),
            new Vector3(-.16f, 0f, 0f), new Vector3(.16f, 0f, 0f)
        };
        // Upper-left and lower-right yards of each style, built the first time a layout needs them.
        readonly Dictionary<RailYard.Style, RailYard[]> m_Yards = new Dictionary<RailYard.Style, RailYard[]>();
        RailYard[] m_ActiveYards = new RailYard[0];
        PhysicsMaterial m_FenceMaterial;
        readonly bool[] m_Fallen = new bool[2];
        System.Random m_Random;
        float m_BuiltSize = -1f;
        float m_PreviousDistance;
        bool m_Active;
        Transform m_Divider;
        Rigidbody m_GateBody;
        HingeJoint m_GateJoint;
        Transform m_GateLeaf;
        Transform m_GateHingePost;
        Transform m_GateLatchPost;
        readonly Transform[] m_DividerSpans = new Transform[2];
        float m_GateWidth;

        public bool IsGateBody(Rigidbody body) => body != null && body == m_GateBody;
        /// <summary>True in the Rail Yards and Closed Yards test environments.</summary>
        public bool RailYardsActive => m_ActiveYards.Length > 0;
        /// <summary>Dogs need gravity and ramp support: the terrain platform or the yards' bridges.</summary>
        bool TerrainMovement => Rules.platformEnabled || (RailYardsActive && m_ActiveYards[0].HasBridge);

        /// <summary>Which rail yards a test environment has, if any.</summary>
        static RailYard.Style? YardStyle(TestEnvironment environment) =>
            environment == TestEnvironment.RailYards ? RailYard.Style.Classic :
            environment == TestEnvironment.ClosedYards ? RailYard.Style.Closed : (RailYard.Style?)null;

        /// <summary>The minecart handle nearest to <paramref name="from"/>, if the layout has minecarts.</summary>
        public bool NearestCartHandle(Vector3 from, out Vector3 handle)
        {
            handle = Vector3.zero;
            var distanceSquared = float.PositiveInfinity;
            foreach (var yard in m_ActiveYards)
                yard.NearestHandle(from, ref handle, ref distanceSquared);
            return !float.IsPositiveInfinity(distanceSquared);
        }

        public bool IsRailCrate(Rigidbody body)
        {
            foreach (var yard in m_ActiveYards)
                if (yard.IsCrate(body)) return true;
            return false;
        }

        public void SetCrateBite(DogBody dog, bool requested)
        {
            if (m_Yards.Count == 0)
            {
                dog.SetBite(false);
                return;
            }
            // Inactive yards only release (their carts were reset when they were switched off).
            foreach (var yards in m_Yards.Values)
                foreach (var yard in yards)
                    yard.SetBite(dog, requested && yard.Active);
        }

        bool NearRailYards(Vector3 local, float clearance)
        {
            foreach (var yard in m_ActiveYards)
                if (yard.Overlaps(local, clearance)) return true;
            return false;
        }

        bool RailYardsBlockSpawn(Vector3 local)
        {
            foreach (var yard in m_ActiveYards)
                if (yard.BlocksSpawn(local, .45f)) return true;
            return false;
        }

        public void Build(DogTagEnvironment env, int index, int seed)
        {
            BuildScenery(env, index, seed);
            for (var i = 0; i < 2; i++)
            {
                Dogs[i] = env.CreateDog(this, i, m_FloorCollider);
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
            var named = CurrentTestEnvironment != TestEnvironment.Custom;
            var spawn1 = SpawnPoint(placed, half, spawn0, named ? Mathf.Min(0.4f * Rules.arenaSize, 8f) :
                Mathf.Min(0.25f * Rules.arenaSize, 5f));
            var yaw0 = named ? Range(0f, 360f) : 0f;
            var yaw1 = named ? Range(0f, 360f) : 0f;
            ItIndex = named ? env.ResolveTestChaser(null) : 0;
            var spawns = new[] { spawn0, spawn1 };
            for (var i = 0; i < 2; i++)
            {
                var dog = new GameObject(env.dogs[i].name);
                dog.transform.SetParent(transform, false);
                var body = dog.AddComponent<DogBody>();
                body.Build(ControlMode.Steering, env.dogs[i], null, FloorY);
                body.ConfigureTerrainMovement(TerrainMovement);
                var toOther = spawns[1 - i] - spawns[i];
                body.Place(transform.TransformPoint(spawns[i]), named ? (i == 0 ? yaw0 : yaw1) :
                    Mathf.Atan2(toOther.x, toOther.z) * Mathf.Rad2Deg);
                body.SetRole(i == ItIndex, false);
            }
        }

        void BuildScenery(DogTagEnvironment env, int index, int seed)
        {
            Env = env;
            Index = index;
            Rules = env.ResolveRules(null);
            CurrentTestEnvironment = env.ResolveTestEnvironment(null);
            LayoutSeed = CurrentTestEnvironment == TestEnvironment.Custom ? seed : env.ResolveTestSeed(null);
            m_Random = new System.Random(LayoutSeed >= 0 ? unchecked(LayoutSeed * 7919 + index) :
                unchecked(System.Environment.TickCount + index * 7919));
            Terrain = Shapes.Pivot(transform, "Terrain Features", Vector3.zero).gameObject.AddComponent<DogTagTerrain>();
            Navigation = gameObject.AddComponent<DogTagNavigation>();
            ConfigureTerrain();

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
            BuildDivider(fenceMaterial);
            m_FenceMaterial = fenceMaterial;
            ConfigureTerrain();

            m_Floor = Shapes.Part(PrimitiveType.Cube, transform, "Floor", Vector3.zero, Vector3.zero, Vector3.one, k_Grass);
            var floorCollider = m_Floor.gameObject.AddComponent<BoxCollider>();
            floorCollider.sharedMaterial = floorMaterial;
            m_FloorCollider = floorCollider;

            for (var i = 0; i < 4; i++)
            {
                m_Walls[i] = Shapes.Part(PrimitiveType.Cube, transform, "Fence" + i, Vector3.zero, Vector3.zero, Vector3.one, k_Fence);
                m_Walls[i].gameObject.AddComponent<BoxCollider>().sharedMaterial = fenceMaterial;
                m_Posts[i] = Shapes.Part(PrimitiveType.Cylinder, transform, "Post" + i, Vector3.zero, Vector3.zero, new Vector3(0.6f, 0.65f, 0.6f), k_Post);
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
                if (RailYardsActive)
                    BuildTreeVisual(o);
                o.bushVisual = Shapes.Pivot(o.bush, "Bush Visual", Vector3.zero);
                Shapes.Part(PrimitiveType.Sphere, o.bushVisual, "Leaves", new Vector3(0f, 0.5f, 0f), Vector3.zero, new Vector3(2f, 1.25f, 2f), k_Bush);
                Shapes.Part(PrimitiveType.Sphere, o.bushVisual, "LeavesTop", new Vector3(0.25f, 0.9f, -0.15f), Vector3.zero, new Vector3(1.2f, 0.9f, 1.2f), k_BushLight);
                Shapes.Part(PrimitiveType.Sphere, o.bushVisual, "LeavesSide", new Vector3(-0.45f, 0.6f, 0.3f), Vector3.zero, new Vector3(1.1f, 0.85f, 1.1f), k_BushLight);
                o.bushCollider = o.bush.gameObject.AddComponent<CapsuleCollider>();
                o.bushCollider.center = new Vector3(0f, RailYardsActive ? .65f : .6f, 0f);
                o.bushCollider.radius = RailYardsActive ? .21f : 1f;
                o.bushCollider.height = RailYardsActive ? 1.3f : 2.4f;
                o.bushCollider.sharedMaterial = fenceMaterial;
                o.root.gameObject.SetActive(false);
                m_Obstacles[i] = o;
            }

            BuildGround(Rules.arenaSize);
        }

        /// <summary>Resizes the floor and fences to a square of side <paramref name="size"/>.</summary>
        void BuildGround(float size)
        {
            m_BuiltSize = size;
            var half = size * 0.5f;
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

        float Range(float min, float max) => min + (float)m_Random.NextDouble() * (max - min);

        void BuildDivider(PhysicsMaterial material)
        {
            m_Divider = Shapes.Pivot(transform, "Gate Interior Divider", Vector3.zero);
            var hinge = Shapes.Pivot(m_Divider, "Interior Gate Hinge", Vector3.zero);
            m_GateLeaf = Shapes.Part(PrimitiveType.Cube, hinge, "Gate Leaf", Vector3.zero,
                Vector3.zero, Vector3.one, k_Crate);
            m_GateLeaf.gameObject.AddComponent<BoxCollider>().sharedMaterial = material;
            m_GateBody = hinge.gameObject.AddComponent<Rigidbody>();
            m_GateBody.mass = 2f;
            m_GateBody.useGravity = false;
            m_GateBody.angularDamping = 2f;
            m_GateBody.interpolation = RigidbodyInterpolation.Interpolate;
            m_GateBody.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
            m_GateJoint = hinge.gameObject.AddComponent<HingeJoint>();
            m_GateJoint.axis = Vector3.up;
            m_GateJoint.autoConfigureConnectedAnchor = false;
            m_GateJoint.limits = new JointLimits { min = -100f, max = 100f };
            m_GateJoint.useLimits = true;
            m_GateHingePost = Shapes.Part(PrimitiveType.Cube, m_Divider, "Gate Hinge Post", Vector3.zero,
                Vector3.zero, new Vector3(0.25f, 1.1f, 0.25f), k_Post);
            m_GateLatchPost = Shapes.Part(PrimitiveType.Cube, m_Divider, "Gate Latch Post", Vector3.zero,
                Vector3.zero, new Vector3(0.25f, 1.1f, 0.25f), k_Post);
            m_GateHingePost.gameObject.AddComponent<BoxCollider>().sharedMaterial = material;
            m_GateLatchPost.gameObject.AddComponent<BoxCollider>().sharedMaterial = material;
            for (var i = 0; i < 2; i++)
            {
                m_DividerSpans[i] = Shapes.Part(PrimitiveType.Cube, m_Divider, "Interior Fence " + (i + 1),
                    Vector3.zero, Vector3.zero, Vector3.one, k_Crate);
                m_DividerSpans[i].gameObject.AddComponent<BoxCollider>().sharedMaterial = material;
            }
        }

        void ConfigureDivider()
        {
            if (m_Divider == null) return;
            m_Divider.gameObject.SetActive(Rules.gateLayout && !RailYardsActive);
            if (!m_Divider.gameObject.activeSelf) return;
            var half = Rules.arenaSize * 0.5f;
            m_GateWidth = Mathf.Min(Rules.arenaSize * 0.21f, 4.2f);
            m_GateHingePost.localPosition = new Vector3(-m_GateWidth * 0.5f, 0.55f, 0f);
            m_GateLatchPost.localPosition = new Vector3(m_GateWidth * 0.5f, 0.55f, 0f);
            m_GateJoint.connectedAnchor = transform.TransformPoint(Vector3.left * m_GateWidth * 0.5f);
            m_GateLeaf.localPosition = new Vector3(m_GateWidth * 0.5f, 0.48f, 0f);
            m_GateLeaf.localScale = new Vector3(m_GateWidth - 0.48f, 0.8f, 0.18f);
            var spanLength = half - m_GateWidth * 0.5f;
            for (var i = 0; i < 2; i++)
            {
                m_DividerSpans[i].localPosition = new Vector3((i == 0 ? -1f : 1f) *
                    (half - spanLength * 0.5f), 0.48f, 0f);
                m_DividerSpans[i].localScale = new Vector3(spanLength, 0.8f, 0.18f);
            }
            if (Application.isPlaying)
            {
                m_GateBody.position = m_GateJoint.connectedAnchor;
                m_GateBody.rotation = transform.rotation;
                m_GateBody.linearVelocity = Vector3.zero;
                m_GateBody.angularVelocity = Vector3.zero;
            }
            else m_GateBody.transform.SetPositionAndRotation(m_GateJoint.connectedAnchor, transform.rotation);
        }

        bool NearDivider(Vector3 local, float clearance)
        {
            if (!Rules.gateLayout || RailYardsActive) return false;
            if (Mathf.Abs(local.z) <= 0.09f + clearance) return true;
            var offset = new Vector2(local.x + m_GateWidth * 0.5f, local.z);
            return offset.x >= -m_GateWidth * 0.18f - clearance &&
                offset.sqrMagnitude <= (m_GateWidth + clearance) * (m_GateWidth + clearance);
        }

        void BuildRailYards(RailYard.Style style)
        {
            var prefix = style == RailYard.Style.Closed ? "Closed " : "";
            m_Yards[style] = new[]
            {
                new RailYard(transform, m_FenceMaterial, prefix + "Upper Left Rail Yard", oppositeCorner: false, style),
                new RailYard(transform, m_FenceMaterial, prefix + "Lower Right Rail Yard", oppositeCorner: true, style)
            };
        }

        static void BuildTreeVisual(Obstacle obstacle)
        {
            var tree = Shapes.Pivot(obstacle.bush, "Tree Visual", Vector3.zero);
            Shapes.Part(PrimitiveType.Cylinder, tree, "Trunk", new Vector3(0f, .65f, 0f), Vector3.zero,
                new Vector3(.38f, .65f, .38f), k_Post);
            Shapes.Part(PrimitiveType.Sphere, tree, "Canopy", new Vector3(0f, 1.55f, 0f), Vector3.zero,
                new Vector3(1.8f, 1.38f, 1.8f), k_Bush);
            Shapes.Part(PrimitiveType.Sphere, tree, "Crown", new Vector3(.2f, 2f, -.13f), Vector3.zero,
                new Vector3(1.2f, 1.1f, 1.2f), k_BushLight);
            obstacle.treeVisual = tree;
        }

        void ConfigureTerrain()
        {
            var style = YardStyle(CurrentTestEnvironment);
            if (style.HasValue && !m_Yards.ContainsKey(style.Value) && m_FenceMaterial != null)
                BuildRailYards(style.Value);
            m_ActiveYards = new RailYard[0];
            foreach (var pair in m_Yards)
            {
                var active = pair.Key == style;
                foreach (var yard in pair.Value)
                {
                    yard.SetActive(active);
                    // Layout resets carts and releases grips even when switching yards off.
                    yard.Layout(Rules.arenaSize);
                }
                if (active) m_ActiveYards = pair.Value;
            }
            var steering = Env.Mode == ControlMode.Steering;
            Terrain.Configure(Rules.arenaSize, (steering || Rules.gateLayout) && Rules.mudEnabled,
                (steering || Rules.gateLayout) && Rules.platformEnabled, Rules.gateLayout, centerPlatform: RailYardsActive);
            ConfigureDivider();
        }

        public float MovementMultiplier(Vector3 position) =>
            Terrain.IsMud(position) ? Mathf.Clamp(Rules.mudSpeedMultiplier, 0.2f, 1f) : 1f;

        /// <summary>Starts a new episode. <paramref name="forced"/> is true for resets requested
        /// by Python (or the first one), which may reseed the arena.</summary>
        public void ResetEpisode(bool forced)
        {
            var parameters = Academy.IsInitialized ? Academy.Instance.EnvironmentParameters : null;
            var previousEnvironment = CurrentTestEnvironment;
            var previousSeed = LayoutSeed;
            CurrentTestEnvironment = Env.ResolveTestEnvironment(parameters);
            Rules = Env.ResolveRules(parameters);
            if (CurrentTestEnvironment != TestEnvironment.Custom)
            {
                LayoutSeed = Env.ResolveTestSeed(parameters);
                m_Random = new System.Random(unchecked(LayoutSeed * 7919 + Index));
            }
            else if (previousEnvironment != TestEnvironment.Custom)
            {
                LayoutSeed = Env.seed;
                m_Random = new System.Random(LayoutSeed >= 0 ? unchecked(LayoutSeed * 7919 + Index) :
                    unchecked(System.Environment.TickCount + Index * 7919));
            }
            if (CurrentTestEnvironment == TestEnvironment.Custom && forced && parameters != null)
            {
                var seed = Mathf.RoundToInt(parameters.GetWithDefault("seed", -1f));
                if (seed >= 0)
                {
                    m_Random = new System.Random(seed * 7919 + Index);
                    LayoutSeed = seed;
                }
            }
            if (previousEnvironment != CurrentTestEnvironment ||
                (CurrentTestEnvironment != TestEnvironment.Custom && previousSeed != LayoutSeed))
                Score[0] = Score[1] = 0;
            if (Mathf.Abs(Rules.arenaSize - m_BuiltSize) > 1e-3f)
            {
                BuildGround(Rules.arenaSize);
            }
            ConfigureTerrain();

            var half = Rules.arenaSize * 0.5f;
            var placed = PlaceObstacles();
            var minSeparation = Mathf.Min(0.4f * Rules.arenaSize, 8f);
            var spawn0 = SpawnPoint(placed, half, null, 0f);
            var spawn1 = SpawnPoint(placed, half, spawn0, minSeparation);
            Dogs[0].Body.Place(transform.TransformPoint(spawn0), Range(0f, 360f));
            Dogs[1].Body.Place(transform.TransformPoint(spawn1), Range(0f, 360f));

            ItIndex = CurrentTestEnvironment != TestEnvironment.Custom ? Env.ResolveTestChaser(parameters) :
                Rules.randomizeIt ? m_Random.Next(2) : EpisodeCount % 2;
            for (var i = 0; i < 2; i++)
            {
                Dogs[i].Body.ConfigureTerrainMovement(TerrainMovement);
                Dogs[i].ResetState(i == ItIndex);
                Dogs[i].Body.uprightAssist = Rules.uprightAssist;
                m_Fallen[i] = false;
            }
            Navigation.Rebuild(this);
            EpisodeStep = 0;
            MaxSteps = Mathf.Max(1, Mathf.RoundToInt(Rules.episodeSeconds / Time.fixedDeltaTime));
            m_PreviousDistance = Distance();
            EpisodeCount++;
            m_Active = true;
        }

        public void RestartTestEpisode()
        {
            // End the old episode for connected trainers before replacing its starting state.
            Finish(true);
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
                if (RailYardsActive && o.treeVisual == null) BuildTreeVisual(o);
                if (o.treeVisual != null) o.treeVisual.gameObject.SetActive(RailYardsActive);
                o.bushVisual.gameObject.SetActive(!RailYardsActive);
                o.bushCollider.center = new Vector3(0f, RailYardsActive ? .65f : .6f, 0f);
                o.bushCollider.radius = RailYardsActive ? .21f : 1f;
                o.bushCollider.height = RailYardsActive ? 1.3f : 2.4f;
                if (i >= Rules.obstacleCount)
                {
                    continue;
                }
                var isCrate = RailYardsActive ? i % 2 == 0 : m_Random.NextDouble() < 0.5;
                Vector3 scale;
                if (isCrate)
                {
                    var maxWidth = RailYardsActive ? 1.25f : 2f;
                    scale = new Vector3(Range(0.8f, maxWidth), Range(0.8f, 1.2f), Range(0.8f, maxWidth));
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
                    if (!Terrain.BlocksPlacement(p, o.radius + 0.8f) &&
                        !NearDivider(p, o.radius + 0.2f) && !NearRailYards(p, o.radius + .15f) &&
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
            var slots = RailYardsActive && m_ActiveYards[0].YardStyle == RailYard.Style.Closed
                ? k_ClosedYardObstacleSlots : k_RailYardObstacleSlots;
            if (RailYardsActive && Rules.obstacleCount == slots.Length && placed.Count != Rules.obstacleCount)
            {
                placed.Clear();
                var width = Mathf.Min(Rules.arenaSize * .04f, .8f);
                for (var i = 0; i < slots.Length; i++)
                {
                    var obstacle = m_Obstacles[i];
                    var position = slots[i] * Rules.arenaSize;
                    obstacle.crate.gameObject.SetActive(i % 2 == 0);
                    obstacle.bush.gameObject.SetActive(i % 2 != 0);
                    obstacle.root.localPosition = position;
                    obstacle.root.localRotation = Quaternion.identity;
                    obstacle.root.localScale = new Vector3(width, 1f, width);
                    obstacle.root.gameObject.SetActive(true);
                    placed.Add((position, width * .9f));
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
                if (Terrain.BlocksPlacement(p, RailYardsActive ? .45f : .9f) || NearDivider(p, 0.6f) || RailYardsBlockSpawn(p))
                {
                    continue;
                }
                if (!obstacles.TrueForAll(q => (q.position - p).magnitude > q.radius + 0.9f))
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
            if (float.IsNegativeInfinity(bestScore))
            {
                // A deterministic search avoids resetting a dog inside the central platform.
                for (var x = -half + margin; x <= half - margin; x += 0.5f)
                {
                    for (var z = -half + margin; z <= half - margin; z += 0.5f)
                    {
                        var p = new Vector3(x, 0f, z);
                        if (Terrain.BlocksPlacement(p, RailYardsActive ? .45f : .9f) ||
                            NearDivider(p, 0.6f) || RailYardsBlockSpawn(p) ||
                            !obstacles.TrueForAll(q => (q.position - p).magnitude > q.radius + 0.9f)) continue;
                        var score = other.HasValue ? (other.Value - p).magnitude : 0f;
                        if (score > bestScore)
                        {
                            best = p;
                            bestScore = score;
                        }
                    }
                }
                if (float.IsNegativeInfinity(bestScore))
                    throw new System.InvalidOperationException("No safe dog spawn; reduce obstacle count or enlarge the arena.");
            }
            return best;
        }

        float Distance()
        {
            var d = Dogs[0].Body.Position - Dogs[1].Body.Position;
            d.y = 0f;
            return d.magnitude;
        }

        public bool CanTag(DogAgent chaser, DogAgent runner)
        {
            return Vector3.Distance(chaser.Body.Position, runner.Body.Position) < Rules.tagRange &&
                chaser.HasLineOfSight();
        }

        void FixedUpdate()
        {
            if (!m_Active)
            {
                return;
            }
            var dt = Time.fixedDeltaTime;
            foreach (var yard in m_ActiveYards)
            {
                yard.Step(dt);
            }
            EpisodeStep++;
            foreach (var dog in Dogs)
            {
                dog.FrozenTime = Mathf.Max(0f, dog.FrozenTime - dt);
                dog.Body.SetRole(dog.IsIt, dog.FrozenTime > 0f);
                if (dog.Body.Mode == ControlMode.Joints && MovementMultiplier(dog.Body.Position) < 1f)
                    dog.Body.ApplyMudDrag(dt);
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

            if (it.FrozenTime <= 0f && CanTag(it, runner))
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
