using System;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.Serialization;

namespace DogTag
{
    public enum TestEnvironment
    {
        Custom,
        Empty,
        Obstacles,
        Mud,
        Platform,
        Gate,
        RailYards,
        /// <summary>Four fenced rooms, one per corner, without Rail Yards' vertical tracks or centre
        /// bridge. The top and bottom tracks enter the two rooms beside them through the only gap in
        /// each fence, a doorway just wider than the minecart, which closes it; a bridge over the fences links the two left rooms, another the two right ones.</summary>
        ClosedYards
    }

    public enum TestChaser
    {
        FirstDog,
        SecondDog
    }

    /// <summary>How the policy moves a dog. Fixed for the lifetime of the process, because it
    /// sets the size of the observation and action vectors.</summary>
    public enum ControlMode
    {
        /// <summary>4 actions: move, turn, sprint, bite. A planar rigidbody moves the dog and the legs
        /// are animated procedurally.</summary>
        Steering,

        /// <summary>22 actions: joint targets and strengths, yaw assist and bite.
        /// The dog is an articulated ragdoll and has to learn to walk.</summary>
        Joints
    }

    /// <summary>Who decides a dog's actions when it is not driven by Python or a model.</summary>
    public enum HeuristicMode
    {
        /// <summary>Dog 0: WASD + Left Shift. Dog 1: arrow keys + Right Shift.</summary>
        Keyboard,

        /// <summary>A hand-written chase / flee policy.</summary>
        Scripted,

        /// <summary>Zero actions (stand still).</summary>
        Idle
    }

    [Serializable]
    public class DogSetup
    {
        public string name = "Dog";

        [Tooltip("Used when no Python trainer or model drives this dog.")]
        public HeuristicMode heuristic = HeuristicMode.Scripted;

        [Tooltip("Always use the heuristic, even when a Python trainer is connected. Python then " +
            "only sees the other dog.")]
        public bool heuristicOnly;

        public Color furColor = new Color(0.86f, 0.62f, 0.32f);
        public Color accentColor = new Color(1f, 0.93f, 0.8f);
        public Color earColor = new Color(0.62f, 0.4f, 0.2f);
        public Color collarColor = new Color(0.2f, 0.45f, 0.95f);
        public bool pointyEars;
    }

    /// <summary>The rules of the game. Every field can be overridden from Python with an
    /// environment parameter of the name in brackets; overrides are read at each episode
    /// start.</summary>
    [Serializable]
    public class TagRules
    {
        [Tooltip("[arena_size] Side length of the square arena in metres (8 to 50).")]
        public float arenaSize = 20f;

        [Tooltip("[num_obstacles] Crates and bushes scattered in the arena each episode (0 to 12).")]
        public int obstacleCount = 8;

        [Header("Terrain (steering mode)")]
        [InspectorName("Gate Layout")]
        [FormerlySerializedAs("andrewLayout")]
        [Tooltip("[gate_layout] Custom only: side bridge, four mud patches and a pushable interior gate. No rail yards.")]
        public bool gateLayout;

        [Tooltip("[mud_enabled] Two fixed mud patches slow both dogs equally.")]
        public bool mudEnabled = true;

        [Range(0.2f, 1f)]
        [Tooltip("[mud_speed_multiplier] Movement speed while standing on mud. No stacking.")]
        public float mudSpeedMultiplier = 0.55f;

        [Tooltip("[platform_enabled] A solid low platform with two opposite ramps; no underpass.")]
        public bool platformEnabled = true;

        [Tooltip("[platform_side_drops] Scripted dogs may use safe, one-way drops from the deck sides.")]
        public bool platformSideDrops = true;

        [Range(0f, 2f)]
        [Tooltip("[max_drop_height] Maximum height of a scripted walk-off route, in metres.")]
        public float maxDropHeight = 1.5f;

        [Header("Game Rules")]
        [Tooltip("[episode_seconds] Episode length in simulated seconds.")]
        public float episodeSeconds = 30f;

        [Tooltip("[tag_ends_episode] End the episode on the first tag. Otherwise roles swap and " +
            "play continues until time runs out.")]
        public bool tagEndsEpisode = true;

        [Tooltip("[tag_range] Tag when the two bodies are closer than this (centre to centre, metres).")]
        public float tagRange = 1.1f;

        [Tooltip("[tag_cooldown] Seconds a newly tagged dog is frozen before it can chase " +
            "(only when roles swap).")]
        public float tagCooldown = 2f;

        [Tooltip("[it_speed_multiplier] Speed multiplier for the chaser in steering mode.")]
        public float itSpeedMultiplier = 1.1f;

        [Tooltip("[tag_reward] Reward for the tagger, minus this for the dog that was tagged.")]
        public float tagReward = 1f;

        [Tooltip("[survival_reward] Spread over the whole episode: the runner earns it and the " +
            "chaser loses it, a little every step.")]
        public float survivalReward = 2f;

        [Tooltip("[distance_reward] Zero-sum shaping per metre the chaser closes (runner gets the " +
            "negative). 0 turns it off.")]
        public float distanceReward = 0.01f;

        [Tooltip("[fall_penalty] Joints mode: penalty for the dog whose torso falls over.")]
        public float fallPenalty = 0.5f;

        [Tooltip("[upright_assist] Joints mode: training-wheels torque pulling each torso upright " +
            "(rad/s² per radian of tilt). 0 is plain physics; anneal it towards 0 as a curriculum.")]
        public float uprightAssist;

        [Tooltip("[end_on_fall] Joints mode: end the episode when a dog falls over.")]
        public bool endOnFall = true;

        [Tooltip("[randomize_it] Pick the chaser at random each episode; otherwise it alternates.")]
        public bool randomizeIt = true;

        public TagRules ForTestEnvironment(TestEnvironment environment, int obstacles)
        {
            var r = (TagRules)MemberwiseClone();
            if (environment == TestEnvironment.Custom) return r;
            r.gateLayout = environment == TestEnvironment.Gate || environment == TestEnvironment.RailYards;
            r.obstacleCount = environment == TestEnvironment.Empty ? 0 : Mathf.Clamp(obstacles, 0, TagArena.MaxObstacles);
            r.mudEnabled = environment == TestEnvironment.Mud || environment == TestEnvironment.Platform ||
                environment == TestEnvironment.Gate;
            r.platformEnabled = environment == TestEnvironment.Platform || r.gateLayout;
            return r;
        }

        public TagRules WithOverrides(EnvironmentParameters p)
        {
            var r = (TagRules)MemberwiseClone();
            if (p == null)
            {
                return r;
            }
            r.arenaSize = Mathf.Clamp(p.GetWithDefault("arena_size", arenaSize), 8f, 50f);
            r.gateLayout = p.GetWithDefault("gate_layout",
                p.GetWithDefault("andrew_layout", gateLayout ? 1f : 0f)) > 0.5f;
            r.obstacleCount = Mathf.Clamp(Mathf.RoundToInt(p.GetWithDefault("num_obstacles", obstacleCount)), 0, TagArena.MaxObstacles);
            r.mudEnabled = p.GetWithDefault("mud_enabled", mudEnabled ? 1f : 0f) > 0.5f;
            r.mudSpeedMultiplier = Mathf.Clamp(p.GetWithDefault("mud_speed_multiplier", mudSpeedMultiplier), 0.2f, 1f);
            r.platformEnabled = p.GetWithDefault("platform_enabled", platformEnabled ? 1f : 0f) > 0.5f;
            r.platformSideDrops = p.GetWithDefault("platform_side_drops", platformSideDrops ? 1f : 0f) > 0.5f;
            r.maxDropHeight = Mathf.Clamp(p.GetWithDefault("max_drop_height", maxDropHeight), 0f, 2f);
            r.episodeSeconds = Mathf.Max(1f, p.GetWithDefault("episode_seconds", episodeSeconds));
            r.tagEndsEpisode = p.GetWithDefault("tag_ends_episode", tagEndsEpisode ? 1f : 0f) > 0.5f;
            r.tagRange = Mathf.Max(0.3f, p.GetWithDefault("tag_range", tagRange));
            r.tagCooldown = Mathf.Max(0f, p.GetWithDefault("tag_cooldown", tagCooldown));
            r.itSpeedMultiplier = Mathf.Max(0.1f, p.GetWithDefault("it_speed_multiplier", itSpeedMultiplier));
            r.tagReward = p.GetWithDefault("tag_reward", tagReward);
            r.survivalReward = p.GetWithDefault("survival_reward", survivalReward);
            r.distanceReward = p.GetWithDefault("distance_reward", distanceReward);
            r.fallPenalty = p.GetWithDefault("fall_penalty", fallPenalty);
            r.uprightAssist = Mathf.Max(0f, p.GetWithDefault("upright_assist", uprightAssist));
            r.endOnFall = p.GetWithDefault("end_on_fall", endOnFall ? 1f : 0f) > 0.5f;
            r.randomizeIt = p.GetWithDefault("randomize_it", randomizeIt ? 1f : 0f) > 0.5f;
            return r;
        }
    }
}
