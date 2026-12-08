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
        public DogAgent CreateDog(TagArena arena, int index, Collider[] ground)
        {
            var setup = dogs[index];
            var go = new GameObject(setup.name);
            go.SetActive(false);
            go.transform.SetParent(arena.transform, false);

            var body = go.AddComponent<DogBody>();
            body.Build(controlMode, setup, ground, arena.FloorY);

            // The behavior has to be fully described before the agent is enabled.
            var behavior = go.AddComponent<BehaviorParameters>();
            behavior.BehaviorName = BehaviorName;
            behavior.TeamId = index;
            behavior.BrainParameters.VectorObservationSize = DogAgent.ObservationSize(controlMode);
            behavior.BrainParameters.NumStackedVectorObservations = 1;
            behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(DogAgent.ActionSize(controlMode));
            behavior.BehaviorType = setup.heuristicOnly ? BehaviorType.HeuristicOnly : BehaviorType.Default;

            var agent = go.AddComponent<DogAgent>();
            agent.MaxStep = 0;
            agent.Arena = arena;
            agent.Index = index;
            agent.Body = body;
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
            }
            var scale = Mathf.Max(1f, Screen.height / 720f);
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));

            var arena = Arenas[Mathf.Clamp(ViewedArena, 0, Arenas.Count - 1)];
            var it = arena.Dogs[arena.ItIndex];
            var text =
                $"<b>Dog Tag</b>  ·  {controlMode}  ·  arena {arena.Index + 1}/{Arenas.Count}  ·  {arena.TimeLeftSeconds:0.0} s left\n" +
                $"<color=#ff5a5a><b>IT:</b></color> {it.name}{(it.FrozenTime > 0f ? "  (counting...)" : "")}\n" +
                $"Tags  {dogs[0].name} <b>{arena.Score[0]}</b> : <b>{arena.Score[1]}</b> {dogs[1].name}\n" +
                $"{dogs[0].name}: {ControllerName(dogs[0])}   {dogs[1].name}: {ControllerName(dogs[1])}\n" +
                "<size=12>WASD + LShift / arrows + RShift drive keyboard dogs  ·  C camera  ·  N next arena</size>";
            GUI.Box(new Rect(12f, 12f, 470f, 112f), text, m_HudStyle);
        }
    }
}
