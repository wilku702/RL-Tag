using System;
using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.SideChannels;
using UnityEngine;

namespace DogTag
{
    /// <summary>
    /// Entry point of the dog tag environment. On Awake it builds <see cref="arenaCount"/>
    /// arenas, each with two <see cref="DogAgent"/>s, entirely from code, so the scene only needs
    /// this component, a camera and a light.
    ///
    /// Both dogs use the behavior "DogTag"; dog 0 is team 0 and dog 1 team 1, so Python sees
    /// them as "DogTag?team=0" and "DogTag?team=1" and self-play trainers treat them as opponents.
    ///
    /// Command line (for builds launched from Python):
    /// <code>
    ///   --dogtag-control steering|joints
    ///   --dogtag-arenas N
    ///   --dogtag-seed N
    ///   --dogtag-dog0 remote|keyboard|scripted|idle   (likewise --dogtag-dog1)
    /// </code>
    /// "remote" lets Python (or a model) drive the dog; the others force a heuristic.
    /// </summary>
    [DefaultExecutionOrder(-100)]
    public class DogTagEnvironment : MonoBehaviour
    {
        public const string BehaviorName = "DogTag";
        public const string PreviewName = "Preview (edit mode only)";
        const float k_ArenaSpacing = 60f;

        [Tooltip("Sets the observation and action sizes, so it is fixed at start. " +
            "Command line: --dogtag-control steering|joints")]
        public ControlMode controlMode = ControlMode.Steering;

        [Tooltip("Opt-in steering observation format: 45 values instead of 38. Requires matching Python/model " +
            "changes. Captured when dogs are created; stop Play before changing. Joints stays at 73 values.")]
        public bool includeTerrainObservations;

        [Tooltip("Copies of the arena, each with its own two dogs. Command line: --dogtag-arenas N")]
        [Range(1, 64)]
        public int arenaCount = 1;

        [Tooltip("Physics steps (0.02 s each) per decision in steering mode.")]
        [Range(1, 20)]
        public int steeringDecisionPeriod = 5;

        [Tooltip("Physics steps (0.02 s each) per decision in joints mode.")]
        [Range(1, 20)]
        public int jointDecisionPeriod = 3;

        [Tooltip("Seed for spawn points and obstacles; -1 seeds from the clock. Python can reseed on " +
            "reset with the 'seed' environment parameter. Command line: --dogtag-seed N")]
        public int seed = -1;

        [Header("Reproducible Test Environments")]
        [Tooltip("Custom preserves Rules. Named tests repeat the same layout and starting state each episode.")]
        public TestEnvironment testEnvironment = TestEnvironment.Custom;

        [Range(0, 16777215)]
        [Tooltip("Case seed for named tests. A different seed creates another reproducible case.")]
        public int testSeed = 42;

        [Range(0, TagArena.MaxObstacles)]
        public int testObstacleCount = 4;

        [Tooltip("The starting chaser in named tests: first or second entry in Dogs.")]
        public TestChaser testChaser = TestChaser.FirstDog;

        public TagRules rules = new TagRules();

        public DogSetup[] dogs =
        {
            new DogSetup
            {
                name = "Biscuit",
                heuristic = HeuristicMode.Keyboard,
                furColor = new Color(0.86f, 0.62f, 0.32f),
                accentColor = new Color(1f, 0.93f, 0.8f),
                earColor = new Color(0.62f, 0.4f, 0.2f),
                collarColor = new Color(0.2f, 0.45f, 0.95f),
                pointyEars = false
            },
            new DogSetup
            {
                name = "Pepper",
                heuristic = HeuristicMode.Scripted,
                furColor = new Color(0.36f, 0.38f, 0.44f),
                accentColor = new Color(0.96f, 0.96f, 0.96f),
                earColor = new Color(0.22f, 0.23f, 0.27f),
                collarColor = new Color(1f, 0.55f, 0.1f),
                pointyEars = true
            }
        };

        public bool showHud = true;

        [Tooltip("Material the dogs and arena are tinted from. Keep it assigned: player builds only " +
            "include shaders referenced by the scene.")]
        public Material baseMaterial;

        public static DogTagEnvironment Instance { get; private set; }
        public ControlMode Mode => controlMode;
        public int DecisionPeriod => controlMode == ControlMode.Steering ? steeringDecisionPeriod : jointDecisionPeriod;
        public List<TagArena> Arenas { get; } = new List<TagArena>();
        public DogTagEventChannel Events { get; private set; }

        /// <summary>The arena shown by the camera and the HUD.</summary>
        public int ViewedArena { get; set; }

        GUIStyle m_HudStyle;
        GUIStyle m_StaminaNameStyle;
        GUIStyle m_StaminaStatusStyle;
        bool m_RestartTestRequested;
        static readonly string[] s_TestNames = { "Empty", "Obstacles", "Mud", "Platform", "Gate", "Rail Yards", "Closed Yards" };

        public TestEnvironment ResolveTestEnvironment(EnvironmentParameters parameters)
        {
            return parameters == null ? testEnvironment : (TestEnvironment)Mathf.Clamp(
                Mathf.RoundToInt(parameters.GetWithDefault("test_environment", (float)testEnvironment)), 0, (int)TestEnvironment.ClosedYards);
        }

        public int ResolveTestSeed(EnvironmentParameters parameters)
        {
            var value = testSeed;
            if (parameters != null)
            {
                var resetSeed = parameters.GetWithDefault("seed", -1f);
                value = Mathf.RoundToInt(parameters.GetWithDefault("test_seed", resetSeed >= 0f ? resetSeed : testSeed));
            }
            return Mathf.Clamp(value, 0, 16777215);
        }

        public int ResolveTestChaser(EnvironmentParameters parameters) => parameters == null ? (int)testChaser :
            Mathf.Clamp(Mathf.RoundToInt(parameters.GetWithDefault("test_chaser", (float)testChaser)), 0, 1);

        public TagRules ResolveRules(EnvironmentParameters parameters)
        {
            var environment = ResolveTestEnvironment(parameters);
            if (environment != TestEnvironment.Custom && controlMode != ControlMode.Steering)
                throw new InvalidOperationException("Named test environments require Steering mode. Use Custom for Joints.");
            return rules.WithOverrides(parameters).ForTestEnvironment(environment, testObstacleCount);
        }

        public void SelectTestEnvironment(TestEnvironment environment)
        {
            if (controlMode != ControlMode.Steering || !Enum.IsDefined(typeof(TestEnvironment), environment)) return;
            testEnvironment = environment;
            m_RestartTestRequested = true;
        }

        void Update()
        {
            if (!m_RestartTestRequested) return;
            m_RestartTestRequested = false;
            foreach (var arena in Arenas) arena.RestartTestEpisode();
        }

        void Awake()
        {
            if (Instance != null && Instance != this)
            {
                Debug.LogError("Only one DogTagEnvironment can exist in a scene.");
                enabled = false;
                return;
            }
            Instance = this;
            // The edit-mode preview (DogTag > Rebuild Preview) gives way to the real arenas.
            var preview = transform.Find(PreviewName);
            if (preview != null)
            {
                preview.gameObject.SetActive(false);
                Destroy(preview.gameObject);
            }
            ApplyCommandLine();
            Shapes.SetBaseMaterial(baseMaterial);

            Events = new DogTagEventChannel();
            SideChannelManager.RegisterSideChannel(Events);
            Academy.Instance.OnEnvironmentReset += OnEnvironmentReset;

            var columns = Mathf.CeilToInt(Mathf.Sqrt(arenaCount));
            for (var i = 0; i < arenaCount; i++)
            {
                var go = new GameObject("Arena " + i);
                go.transform.SetParent(transform, false);
                go.transform.localPosition = new Vector3(i % columns * k_ArenaSpacing, 0f, i / columns * k_ArenaSpacing);
                var arena = go.AddComponent<TagArena>();
                Arenas.Add(arena);
                arena.Build(this, i, seed);
            }
        }

        void OnDestroy()
        {
            if (Instance != this)
            {
                return;
            }
            Instance = null;
            if (Events != null)
            {
                SideChannelManager.UnregisterSideChannel(Events);
            }
            if (Academy.IsInitialized)
            {
                Academy.Instance.OnEnvironmentReset -= OnEnvironmentReset;
            }
        }

        /// <summary>Called by the Academy on its first step and whenever Python resets.</summary>
        void OnEnvironmentReset()
        {
            foreach (var arena in Arenas)
            {
                arena.ResetEpisode(true);
            }
        }

        /// <summary>Creates an inactive dog; the arena activates it once both dogs exist.</summary>
        public DogAgent CreateDog(TagArena arena, int index, Collider floor)
        {
            var setup = dogs[index];
            var go = new GameObject(setup.name);
            go.SetActive(false);
            go.transform.SetParent(arena.transform, false);

            var body = go.AddComponent<DogBody>();
            body.Build(controlMode, setup, floor, arena.FloorY);
            body.SetGroundSurfaces(arena.GroundSurfaces);

            // The behavior has to be fully described before the agent is enabled.
            var behavior = go.AddComponent<BehaviorParameters>();
            behavior.BehaviorName = BehaviorName;
            behavior.TeamId = index;
            behavior.BrainParameters.VectorObservationSize = DogAgent.ObservationSize(controlMode, includeTerrainObservations);
            behavior.BrainParameters.NumStackedVectorObservations = 1;
            behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(DogAgent.ActionSize(controlMode));
            behavior.BehaviorType = setup.heuristicOnly ? BehaviorType.HeuristicOnly : BehaviorType.Default;

            var agent = go.AddComponent<DogAgent>();
            agent.MaxStep = 0;
            agent.Arena = arena;
            agent.Index = index;
            agent.Body = body;
            agent.ConfigureTerrainObservations(includeTerrainObservations);
            agent.heuristic = setup.heuristic;

            var requester = go.AddComponent<DecisionRequester>();
            requester.DecisionPeriod = DecisionPeriod;
            requester.TakeActionsBetweenDecisions = true;
            return agent;
        }

        void ApplyCommandLine()
        {
            var args = Environment.GetCommandLineArgs();
            for (var i = 0; i < args.Length - 1; i++)
            {
                var value = args[i + 1].ToLowerInvariant();
                switch (args[i])
                {
                    case "--dogtag-control":
                        if (value == "steering" || value == "joints")
                        {
                            controlMode = value == "joints" ? ControlMode.Joints : ControlMode.Steering;
                        }
                        else
                        {
                            Debug.LogWarning($"--dogtag-control: expected steering or joints, got '{value}'.");
                        }
                        break;
                    case "--dogtag-arenas":
                        if (int.TryParse(value, out var count))
                        {
                            arenaCount = Mathf.Clamp(count, 1, 64);
                        }
                        break;
                    case "--dogtag-seed":
                        int.TryParse(value, out seed);
                        break;
                    case "--dogtag-terrain-observations":
                        if (value == "1" || value == "true" || value == "on") includeTerrainObservations = true;
                        else if (value == "0" || value == "false" || value == "off") includeTerrainObservations = false;
                        else Debug.LogWarning("--dogtag-terrain-observations expects on or off.");
                        break;
                    case "--dogtag-dog0":
                        ApplyDogArgument(dogs[0], value);
                        break;
                    case "--dogtag-dog1":
                        ApplyDogArgument(dogs[1], value);
                        break;
                }
            }
        }

        static void ApplyDogArgument(DogSetup setup, string value)
        {
            switch (value)
            {
                case "remote":
                    setup.heuristicOnly = false;
                    break;
                case "keyboard":
                    setup.heuristic = HeuristicMode.Keyboard;
                    setup.heuristicOnly = true;
                    break;
                case "scripted":
                    setup.heuristic = HeuristicMode.Scripted;
                    setup.heuristicOnly = true;
                    break;
                case "idle":
                    setup.heuristic = HeuristicMode.Idle;
                    setup.heuristicOnly = true;
                    break;
                default:
                    Debug.LogWarning($"Unknown dog controller '{value}'; expected remote, keyboard, scripted or idle.");
                    break;
            }
        }

        string ControllerName(DogSetup setup)
        {
            if (!setup.heuristicOnly && Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
            {
                return "Python";
            }
            switch (setup.heuristic)
            {
                case HeuristicMode.Keyboard:
                    return "keyboard";
                case HeuristicMode.Scripted:
                    return "scripted";
                default:
                    return "idle";
            }
        }

        void OnGUI()
        {
            if (!showHud || Arenas.Count == 0)
            {
                return;
            }
            if (m_HudStyle == null)
            {
                m_HudStyle = new GUIStyle(GUI.skin.box)
                {
                    alignment = TextAnchor.UpperLeft,
                    fontSize = 14,
                    richText = true,
                    padding = new RectOffset(10, 10, 8, 8)
                };
                m_HudStyle.normal.textColor = Color.white;
                m_HudStyle.wordWrap = true;
                m_StaminaNameStyle = new GUIStyle(GUI.skin.label)
                {
                    fontSize = 14,
                    clipping = TextClipping.Clip,
                    alignment = TextAnchor.MiddleLeft
                };
                m_StaminaNameStyle.normal.textColor = Color.white;
                m_StaminaStatusStyle = new GUIStyle(m_StaminaNameStyle)
                {
                    fontSize = 12,
                    alignment = TextAnchor.MiddleRight
                };
            }
            var scale = Mathf.Max(1f, Screen.height / 720f);
            var previousMatrix = GUI.matrix;
            var previousColor = GUI.color;
            try
            {
                GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
                var arena = Arenas[Mathf.Clamp(ViewedArena, 0, Arenas.Count - 1)];
                var it = arena.Dogs[arena.ItIndex];
                var text =
                    $"<b>Dog Tag</b>  ·  {controlMode}  ·  arena {arena.Index + 1}/{Arenas.Count}  ·  {arena.TimeLeftSeconds:0.0} s left\n" +
                    $"Environment: {arena.CurrentTestEnvironment}" +
                    (arena.CurrentTestEnvironment == TestEnvironment.Custom ? "\n" : $"  ·  Seed: {arena.LayoutSeed}\n") +
                    $"<color=#ff5a5a><b>IT:</b></color> {it.name}{(it.FrozenTime > 0f ? "  (counting...)" : "")}\n" +
                    $"Tags  {dogs[0].name} <b>{arena.Score[0]}</b> : <b>{arena.Score[1]}</b> {dogs[1].name}\n" +
                    $"{dogs[0].name}: {ControllerName(dogs[0])}   {dogs[1].name}: {ControllerName(dogs[1])}";
                if (arena.RailYardsActive)
                    text += "\n<size=12>Hold E (Biscuit) or Right Ctrl (Pepper) to bite a minecart handle</size>";
                var width = Mathf.Min(470f, Screen.width / scale - 24f);
                if (width <= 0f) return;
                var headerHeight = m_HudStyle.CalcHeight(new GUIContent(text), width);
                var hasStamina = controlMode == ControlMode.Steering;
                var columns = width - 20f >= 444f ? 6 : width - 20f >= 222f ? 3 : 1;
                var toolbarHeight = 26f * Mathf.CeilToInt((float)s_TestNames.Length / columns);
                GUI.Box(new Rect(12f, 12f, width, headerHeight + (hasStamina ? 140f + toolbarHeight : 0f)), text, m_HudStyle);
                if (hasStamina)
                {
                    for (var i = 0; i < 2; i++)
                    {
                        DrawStamina(new Rect(22f, 12f + headerHeight + i * 48f, width - 20f, 42f),
                            arena.Dogs[i], dogs[i]);
                    }
                    var toolbarY = 12f + headerHeight + 100f;
                    var enabled = GUI.enabled;
                    var connected = Academy.IsInitialized && Academy.Instance.IsCommunicatorOn;
                    GUI.enabled = enabled && !connected;
                    var selected = (int)arena.CurrentTestEnvironment - 1;
                    var next = GUI.SelectionGrid(new Rect(22f, toolbarY, width - 20f, toolbarHeight), selected, s_TestNames, columns);
                    if (next >= 0 && next != selected) SelectTestEnvironment((TestEnvironment)(next + 1));
                    GUI.enabled = enabled && !connected && arena.CurrentTestEnvironment != TestEnvironment.Custom;
                    if (GUI.Button(new Rect(22f, toolbarY + toolbarHeight + 4f, width - 20f, 24f),
                        new GUIContent("Replay Case", "Restart this layout and starting state.")))
                        m_RestartTestRequested = true;
                    GUI.enabled = enabled;
                }
            }
            finally
            {
                GUI.matrix = previousMatrix;
                GUI.color = previousColor;
            }
        }

        void DrawStamina(Rect row, DogAgent agent, DogSetup setup)
        {
            var stamina = Mathf.Clamp01(agent.Stamina);
            var state = stamina <= 0f ? "Empty" : agent.Sprinting ? "Sprinting" :
                stamina >= 0.999f ? "Full" : "Recovering";
            var status = $"{Mathf.RoundToInt(stamina * 100f)}%  {state}";
            var statusWidth = m_StaminaStatusStyle.CalcSize(new GUIContent(status)).x + 8f;
            DrawHudColor(new Rect(row.x, row.y + 6f, 10f, 10f), setup.collarColor);
            GUI.Label(new Rect(row.x + 16f, row.y, Mathf.Max(0f, row.width - statusWidth - 20f), 22f),
                $"{setup.name} ({(agent.IsIt ? "Chaser" : "Runner")})", m_StaminaNameStyle);
            GUI.Label(new Rect(row.xMax - statusWidth, row.y, statusWidth, 22f), status, m_StaminaStatusStyle);
            var track = new Rect(row.x, row.y + 26f, row.width, 10f);
            DrawHudColor(track, new Color(0.12f, 0.14f, 0.15f, 1f));
            var fill = stamina <= 0.25f ? new Color(1f, 0.66f, 0.2f) : new Color(0.3f, 0.85f, 0.58f);
            if (stamina <= 0f) fill = new Color(1f, 0.3f, 0.3f);
            DrawHudColor(new Rect(track.x, track.y, track.width * stamina, track.height), fill);
        }

        static void DrawHudColor(Rect rect, Color color)
        {
            if (rect.width <= 0f || rect.height <= 0f) return;
            var previous = GUI.color;
            GUI.color = color;
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = previous;
        }
    }
}
