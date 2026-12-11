using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.AI;
using UnityEngine.InputSystem;

namespace DogTag
{
    /// <summary>
    /// One dog in a game of tag. The <see cref="TagArena"/> owns the rules, rewards and resets;
    /// this class turns the world into observations and actions into movement.
    ///
    /// Observations are ego-centric: vectors are expressed in the dog's heading frame (its
    /// facing direction flattened onto the floor: x right, z forward).
    /// <code>
    ///  0     is it (1 = chaser)
    ///  1     own freeze time left (0..1)
    ///  2     opponent freeze time left (0..1)
    ///  3-4   own velocity (x, z) / 8 m/s
    ///  5     own yaw rate / 2π rad/s
    ///  6-7   own position in the arena (x, z) / half arena size
    ///  8-9   own facing in the arena (x, z)
    ///  10-11 opponent position relative to self (x, z) / arena size
    ///  12    distance to opponent / arena diagonal
    ///  13-14 opponent velocity (x, z) / 8 m/s
    ///  15-16 opponent facing relative to own (x, z)
    ///  17    own stamina (0..1, always 1 in joints mode)
    ///  18    opponent stamina
    ///  19    episode time left (1..0)
    ///  20    line of sight to opponent (1 = clear)
    ///  21-36 16 rays at 22.5° steps clockwise from straight ahead: distance to the nearest wall
    ///        or obstacle / (1.5 × arena size)
    ///  37    successfully gripping a minecart (0 or 1; 0 without a grippable object)
    /// Joints mode adds:
    ///  38-40 gravity direction in torso space
    ///  41-43 torso angular velocity in torso space / 10 rad/s
    ///  44    torso height above the floor / standing height
    ///  45-56 per leg (FL, FR, RL, RR): hip pitch, hip roll, knee pitch / 90 degrees
    ///  57-64 per leg: upper and lower joint strength (0..1)
    ///  65-72 per leg: upper and lower segment touching the floor
    /// Steering with terrain observations enabled appends:
    ///  38    standing on mud (0 or 1)
    ///  39    own foot elevation above arena floor / arena size
    ///  40    opponent torso height minus own torso height / arena size
    ///  41    own vertical velocity / 8 m/s
    ///  42-44 ground-map distance to mud at -45, 0, +45 degrees / 5 m (1 = no hit in range)
    ///  45-46 direction to the nearest minecart handle (x, z), a unit vector; 0, 0 without minecarts
    ///  47    distance to that handle / 10 m, at most 1 (1 without minecarts)
    /// </code>
    /// Actions (continuous, [-1, 1]):
    /// <code>
    /// Steering: 0 move (backwards at 0.75 of the forward speed and acceleration), 1 turn, 2 sprint
    /// (&gt; 0, either direction),
    /// 3 bite (&gt; 0.5)
    /// Joints:   see <see cref="DogBody.ActuateJoints"/> (21 values), then bite
    /// </code>
    /// </summary>
    public class DogAgent : Agent
    {
        public const int RayCount = 16;
        public const int SharedObservationSize = 22 + RayCount;
        public const int JointObservationSize = 3 + 3 + 1 + DogBody.JointAxisCount + DogBody.SegmentCount * 2;
        public const int SteeringActionSize = 4;
        public const int TerrainObservationSize = 10;
        public const float MudObservationRange = 5f;
        public const float HandleObservationRange = 10f;
        const float k_SpeedScale = 1f / 8f;
        const float k_RayHeight = 0.5f;

        public static int ObservationSize(ControlMode mode, bool terrainObservations = false) =>
            SharedObservationSize + (mode == ControlMode.Steering
                ? (terrainObservations ? TerrainObservationSize : 0)
                : JointObservationSize);

        public static int ActionSize(ControlMode mode) =>
            mode == ControlMode.Steering ? SteeringActionSize : DogBody.JointActionSize + 1;

        public TagArena Arena;
        public int Index;
        public DogBody Body;
        public HeuristicMode heuristic = HeuristicMode.Scripted;

        [Header("Stamina (steering)")]
        [Tooltip("Seconds of sprinting from a full tank.")]
        public float sprintSeconds = 2.5f;
        [Tooltip("Seconds to refill an empty tank while not sprinting.")]
        public float staminaRecoverySeconds = 5f;

        public bool IsIt { get; private set; }
        public float FrozenTime { get; set; }
        public float Stamina { get; private set; } = 1f;
        public bool Sprinting { get; private set; }
        public DogAgent Opponent => Arena.Dogs[1 - Index];
        public bool UsesTerrainObservations { get; private set; }

        public void ConfigureTerrainObservations(bool enabled)
        {
            if (isActiveAndEnabled)
                throw new System.InvalidOperationException("Observation format must be configured before enabling the agent.");
            UsesTerrainObservations = enabled && Body.Mode == ControlMode.Steering;
            var behavior = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (behavior != null)
                behavior.BrainParameters.VectorObservationSize = ObservationSize(Body.Mode, UsesTerrainObservations);
        }

        readonly float[] m_JointActions = new float[DogBody.JointActionSize];
        readonly float[] m_Rays = new float[RayCount];
        readonly RaycastHit[] m_Hits = new RaycastHit[16];
        float m_GaitPhase;
        Vector3 m_AvoidHeading;
        float m_AvoidUntil;
        NavMeshPath m_ScriptedPath;
        Vector3 m_EscapeTarget;
        float m_EscapeCountdown;
        bool m_HasEscapeTarget;
        readonly DogTagNavigation.DropTraversal m_DropTraversal = new DogTagNavigation.DropTraversal();
        readonly DogTagNavigation.RouteProgress m_EscapeRoute = new DogTagNavigation.RouteProgress();

        public void ResetState(bool isIt)
        {
            SetIt(isIt, 0f);
            Stamina = 1f;
            Sprinting = false;
            Body.SetBite(false);
            m_GaitPhase = 0f;
            m_EscapeCountdown = 0f;
            m_HasEscapeTarget = false;
            m_EscapeRoute.Reset();
            m_DropTraversal.Reset();
        }

        public void SetIt(bool isIt, float frozenTime)
        {
            if (IsIt != isIt)
            {
                m_EscapeCountdown = 0f;
                m_HasEscapeTarget = false;
                m_EscapeRoute.Reset();
            }
            IsIt = isIt;
            FrozenTime = frozenTime;
            m_AvoidUntil = 0f;
            Body.SetRole(isIt, frozenTime > 0f);
        }

        float FreezeFraction(DogAgent dog) =>
            dog.FrozenTime <= 0f ? 0f : Mathf.Clamp01(dog.FrozenTime / Mathf.Max(Arena.Rules.tagCooldown, 0.01f));

        public override void CollectObservations(VectorSensor sensor)
        {
            var rules = Arena.Rules;
            var size = rules.arenaSize;
            var forward = Body.HeadingForward;
            var toHeading = Quaternion.Inverse(Quaternion.LookRotation(forward, Vector3.up));
            var opponent = Opponent.Body;

            sensor.AddObservation(IsIt ? 1f : 0f);
            sensor.AddObservation(FreezeFraction(this));
            sensor.AddObservation(FreezeFraction(Opponent));

            var velocity = toHeading * Body.Velocity;
            sensor.AddObservation(velocity.x * k_SpeedScale);
            sensor.AddObservation(velocity.z * k_SpeedScale);
            sensor.AddObservation(Body.YawRate / (2f * Mathf.PI));

            var local = Body.Position - Arena.Center;
            sensor.AddObservation(local.x / (size * 0.5f));
            sensor.AddObservation(local.z / (size * 0.5f));
            sensor.AddObservation(forward.x);
            sensor.AddObservation(forward.z);

            var offset = opponent.Position - Body.Position;
            offset.y = 0f;
            var relative = toHeading * offset;
            sensor.AddObservation(relative.x / size);
            sensor.AddObservation(relative.z / size);
            sensor.AddObservation(offset.magnitude / (size * Mathf.Sqrt(2f)));

            var opponentVelocity = toHeading * opponent.Velocity;
            sensor.AddObservation(opponentVelocity.x * k_SpeedScale);
            sensor.AddObservation(opponentVelocity.z * k_SpeedScale);
            var opponentFacing = toHeading * opponent.HeadingForward;
            sensor.AddObservation(opponentFacing.x);
            sensor.AddObservation(opponentFacing.z);

            sensor.AddObservation(Stamina);
            sensor.AddObservation(Opponent.Stamina);
            sensor.AddObservation(Arena.TimeLeftFraction);
            sensor.AddObservation(HasLineOfSight() ? 1f : 0f);

            CastRays();
            var rayLength = Arena.RayLength;
            for (var i = 0; i < RayCount; i++)
            {
                sensor.AddObservation(m_Rays[i] / rayLength);
            }
            sensor.AddObservation(Body.IsBiting ? 1f : 0f);

            if (Body.Mode == ControlMode.Joints)
            {
                var toTorso = Quaternion.Inverse(Body.Torso.rotation);
                sensor.AddObservation(toTorso * Vector3.down);
                sensor.AddObservation(toTorso * Body.Torso.angularVelocity / 10f);
                sensor.AddObservation((Body.Position.y - Arena.FloorY) / DogBody.StandHeight);
                foreach (var leg in Body.Legs)
                {
                    sensor.AddObservation(Body.JointAngles(leg) / 90f);
                }
                foreach (var leg in Body.Legs)
                {
                    sensor.AddObservation(leg.upperStrength);
                    sensor.AddObservation(leg.lowerStrength);
                }
                foreach (var leg in Body.Legs)
                {
                    sensor.AddObservation(leg.upperContact.Touching ? 1f : 0f);
                    sensor.AddObservation(leg.lowerContact.Touching ? 1f : 0f);
                }
            }
            else if (UsesTerrainObservations)
            {
                sensor.AddObservation(Arena.Terrain.IsMud(Body.Position) ? 1f : 0f);
                sensor.AddObservation(Mathf.Clamp((Body.Position.y - DogBody.StandHeight - Arena.FloorY) / size, -1f, 1f));
                sensor.AddObservation(Mathf.Clamp((opponent.Position.y - Body.Position.y) / size, -1f, 1f));
                sensor.AddObservation(Mathf.Clamp(Body.Velocity.y * k_SpeedScale, -1f, 1f));
                for (var angle = -45; angle <= 45; angle += 45)
                {
                    var direction = Quaternion.Euler(0f, angle, 0f) * forward;
                    sensor.AddObservation(Arena.Terrain.DistanceToMud(Body.Position, direction, MudObservationRange) /
                        MudObservationRange);
                }
                if (Arena.NearestCartHandle(Body.Position, out var handle))
                {
                    var toHandle = handle - Body.Position;
                    toHandle.y = 0f;
                    var distance = toHandle.magnitude;
                    var direction = distance > 1e-4f ? toHeading * (toHandle / distance) : Vector3.zero;
                    sensor.AddObservation(direction.x);
                    sensor.AddObservation(direction.z);
                    sensor.AddObservation(Mathf.Min(distance / HandleObservationRange, 1f));
                }
                else
                {
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f);
                    sensor.AddObservation(1f);
                }
            }
        }

        Vector3 RayOrigin => Body.Position + Vector3.up * (k_RayHeight - DogBody.StandHeight);

        Vector3 RayDirection(int i) => Quaternion.Euler(0f, i * 360f / RayCount, 0f) * Body.HeadingForward;

        /// <summary>Fills <see cref="m_Rays"/> with distances (metres) to the nearest scenery
        /// collider, including the movable gate. Dogs are skipped.</summary>
        void CastRays()
        {
            var origin = RayOrigin;
            var length = Arena.RayLength;
            for (var i = 0; i < RayCount; i++)
            {
                m_Rays[i] = NearestScenery(origin, RayDirection(i), length);
            }
        }

        float NearestScenery(Vector3 origin, Vector3 direction, float length)
        {
            var nearest = length;
            var count = Physics.RaycastNonAlloc(origin, direction, m_Hits, length, Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore);
            for (var h = 0; h < count; h++)
            {
                var body = m_Hits[h].collider.attachedRigidbody;
                if ((body == null || Arena.IsGateBody(body) || Arena.IsRailCrate(body)) && m_Hits[h].distance < nearest)
                {
                    nearest = m_Hits[h].distance;
                }
            }
            return nearest;
        }

        public bool HasLineOfSight()
        {
            var origin = RayOrigin;
            var target = Opponent.Body.Position + Vector3.up * (k_RayHeight - DogBody.StandHeight);
            var offset = target - origin;
            var distance = offset.magnitude;
            return distance < 1e-3f || NearestScenery(origin, offset / distance, distance) >= distance;
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            var a = actions.ContinuousActions;
            var dt = Time.fixedDeltaTime;
            var frozen = FrozenTime > 0f;
            Arena.SetCrateBite(Body, !frozen && a[a.Length - 1] > .5f);
            if (Body.Mode == ControlMode.Steering)
            {
                var move = frozen ? 0f : Mathf.Clamp(a[0], -1f, 1f);
                var turn = Mathf.Clamp(a[1], -1f, 1f);
                Sprinting = a[2] > 0f && Stamina > 0f && Mathf.Abs(move) > 0.1f;
                Stamina = Sprinting
                    ? Mathf.Max(0f, Stamina - dt / sprintSeconds)
                    : Mathf.Min(1f, Stamina + dt / staminaRecoverySeconds);
                var speed = Sprinting ? Body.sprintSpeed : Body.runSpeed;
                if (IsIt)
                {
                    speed *= Arena.Rules.itSpeedMultiplier;
                }
                speed *= Arena.MovementMultiplier(Body.Position);
                Body.Steer(move, turn, speed, dt);
            }
            else
            {
                for (var i = 0; i < m_JointActions.Length; i++)
                {
                    // A frozen dog stands still: rest pose at full strength.
                    m_JointActions[i] = frozen ? (i >= DogBody.JointAxisCount && i < DogBody.JointActionSize - 1 ? 1f : 0f) : a[i];
                }
                Body.ActuateJoints(m_JointActions);
            }
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var a = actionsOut.ContinuousActions;
            for (var i = 0; i < a.Length; i++)
            {
                a[i] = 0f;
            }
            float move = 0f, turn = 0f;
            bool sprint = false, bite = false;
            switch (heuristic)
            {
                case HeuristicMode.Keyboard:
                    ReadKeyboard(ref move, ref turn, ref sprint, ref bite);
                    break;
                case HeuristicMode.Scripted:
                    Scripted(ref move, ref turn, ref sprint);
                    break;
            }

            if (Body.Mode == ControlMode.Steering)
            {
                a[0] = move;
                a[1] = turn;
                a[2] = sprint ? 1f : -1f;
            }
            else
            {
                Trot(a, move, turn);
            }
            a[a.Length - 1] = bite ? 1f : 0f;
        }

        void ReadKeyboard(ref float move, ref float turn, ref bool sprint, ref bool bite)
        {
            var keyboard = Keyboard.current;
            if (keyboard == null)
            {
                return;
            }
            if (Index == 0)
            {
                move = (keyboard.wKey.isPressed ? 1f : 0f) - (keyboard.sKey.isPressed ? 1f : 0f);
                turn = (keyboard.dKey.isPressed ? 1f : 0f) - (keyboard.aKey.isPressed ? 1f : 0f);
                sprint = keyboard.leftShiftKey.isPressed;
                bite = keyboard.eKey.isPressed;
            }
            else
            {
                move = (keyboard.upArrowKey.isPressed ? 1f : 0f) - (keyboard.downArrowKey.isPressed ? 1f : 0f);
                turn = (keyboard.rightArrowKey.isPressed ? 1f : 0f) - (keyboard.leftArrowKey.isPressed ? 1f : 0f);
                sprint = keyboard.rightShiftKey.isPressed;
                bite = keyboard.rightCtrlKey.isPressed;
            }
        }

        /// <summary>A simple baseline: the chaser runs at where the runner is heading; the runner
        /// flees while being pushed away from walls and obstacles.</summary>
        void Scripted(ref float move, ref float turn, ref bool sprint)
        {
            if (Body.Mode == ControlMode.Steering && NavigateScripted(ref move, ref turn, ref sprint)) return;
            var me = Body.Position;
            var other = Opponent.Body.Position;
            var away = me - other;
            away.y = 0f;
            var distance = away.magnitude;
            CastRays();

            Vector3 desired;
            if (IsIt)
            {
                var lead = Mathf.Clamp(distance / Body.sprintSpeed, 0f, 0.8f);
                var target = other + Opponent.Body.Velocity * lead;
                desired = target - me;
                sprint = Stamina > 0.2f;
            }
            else
            {
                desired = away.normalized;
                for (var i = 0; i < RayCount; i++)
                {
                    if (m_Rays[i] < 4f)
                    {
                        desired -= RayDirection(i) * ((4f - m_Rays[i]) / 4f * 1.5f);
                    }
                }
                sprint = Stamina > 0.1f;
            }
            desired.y = 0f;
            if (desired.sqrMagnitude < 1e-4f)
            {
                desired = Vector3.Cross(Vector3.up, away);
            }

            var heading = Body.HeadingForward;
            var angle = Vector3.SignedAngle(heading, desired, Vector3.up);
            var rayStep = 360f / RayCount;
            var desiredRay = (Mathf.RoundToInt(angle / rayStep) + RayCount) % RayCount;
            if (Time.fixedTime < m_AvoidUntil)
            {
                desired = m_AvoidHeading;
            }
            else if (m_Rays[desiredRay] < 1.4f)
            {
                // Pick a clear world-space heading and hold it briefly so a flat wall
                // cannot flip the preferred side on every decision.
                var bestScore = float.NegativeInfinity;
                var goalDirection = desired.normalized;
                for (var i = 0; i < RayCount; i++)
                {
                    var direction = RayDirection(i);
                    var score = Mathf.Min(m_Rays[i], 3f) +
                        Vector3.Dot(direction, goalDirection) + 0.25f * Vector3.Dot(direction, heading);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        m_AvoidHeading = direction;
                    }
                }
                m_AvoidUntil = Time.fixedTime + 0.45f;
                desired = m_AvoidHeading;
            }

            angle = Vector3.SignedAngle(heading, desired, Vector3.up);
            turn = Mathf.Clamp(angle / 60f, -1f, 1f);
            move = Mathf.Clamp01(1f - Mathf.Abs(angle) / 90f);
            sprint &= Mathf.Abs(angle) < 30f;
        }

        bool NavigateScripted(ref float move, ref float turn, ref bool sprint)
        {
            var navigation = Arena.Navigation;
            if (navigation == null) return false;
            if (m_ScriptedPath == null) m_ScriptedPath = new NavMeshPath();
            var me = Body.Position;
            var other = Opponent.Body.Position;
            Vector3 target;
            if (IsIt)
            {
                target = other;
            }
            else
            {
                if (!m_DropTraversal.active)
                {
                    m_EscapeCountdown -= Arena.Env.DecisionPeriod * Time.fixedDeltaTime;
                    if (!m_HasEscapeTarget || m_EscapeCountdown <= 0f || Vector3.Distance(me, m_EscapeTarget) < 1f)
                    {
                        Vector3? current = m_HasEscapeTarget ? m_EscapeTarget : (Vector3?)null;
                        if (!navigation.EscapeTarget(me, other, Body.HeadingForward, current, out m_EscapeTarget)) return false;
                        m_HasEscapeTarget = true;
                        m_EscapeCountdown = 0.4f;
                    }
                }
                target = m_EscapeTarget;
            }
            if (!navigation.Direction(me, target, m_ScriptedPath, m_DropTraversal,
                IsIt ? null : m_EscapeRoute, out var desired))
            {
                m_EscapeCountdown = 0f;
                return false;
            }
            if (desired.sqrMagnitude < 0.01f) return true;
            var angle = Vector3.SignedAngle(Body.HeadingForward, desired, Vector3.up);
            turn = Mathf.Clamp(angle / 40f, -1f, 1f);
            // Keep moving through ordinary bends; pivot only when the route is behind us.
            move = Mathf.Max(0f, Mathf.Cos(angle * Mathf.Deg2Rad));
            sprint = Mathf.Abs(angle) < 20f && desired.magnitude > 2f && Stamina > 0.2f &&
                !m_DropTraversal.active;
            return true;
        }

        /// <summary>Joints mode heuristic: an open-loop trot (diagonal legs in phase) whose stride
        /// follows <paramref name="move"/>, steered with the yaw assist.</summary>
        void Trot(ActionSegment<float> a, float move, float turn)
        {
            const float frequency = 2f;
            const float hipSwing = 0.8f;
            const float kneeLift = 0.7f;
            var period = Arena.Env.DecisionPeriod * Time.fixedDeltaTime;
            m_GaitPhase += 2f * Mathf.PI * frequency * period * (Mathf.Abs(move) > 0.05f || Mathf.Abs(turn) > 0.05f ? 1f : 0f);
            var stride = Mathf.Max(Mathf.Abs(move), 0.5f * Mathf.Abs(turn));
            var direction = move < -0.05f ? -1f : 1f;
            var i = 0;
            for (var leg = 0; leg < DogBody.LegCount; leg++)
            {
                var front = leg < 2;
                var phase = m_GaitPhase + (leg == 0 || leg == 3 ? 0f : Mathf.PI);
                var swing = Mathf.Max(0f, -Mathf.Cos(phase) * direction);
                a[i++] = hipSwing * stride * Mathf.Sin(phase) * direction;
                a[i++] = 0f;
                a[i++] = (front ? 1f : -1f) * kneeLift * stride * swing;
            }
            for (var s = 0; s < DogBody.SegmentCount; s++)
            {
                a[i++] = 1f;
            }
            a[i] = turn;
        }
    }
}
