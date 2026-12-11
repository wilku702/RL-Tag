using System.Collections.Generic;
using UnityEngine;

namespace DogTag
{
    /// <summary>
    /// Builds a cartoon dog out of primitives and moves it in one of two ways:
    /// <list type="bullet">
    /// <item><b>Steering</b>: an upright rigidbody, with gravity and ground support when platforms
    /// are enabled. The legs are animated with a trot cycle that follows its speed.</item>
    /// <item><b>Joints</b>: torso, upper legs and lower legs are separate rigidbodies connected by
    /// ConfigurableJoints. Each hip has a pitch and a roll axis and each knee a pitch axis; the
    /// policy sets their target angles and strengths, Puppo/Huggy style.</item>
    /// </list>
    /// Torso space: +z forward, +y up, origin at the centre of the torso.
    /// </summary>
    public class DogBody : MonoBehaviour
    {
        public const float UpperLegLength = 0.16f;
        public const float LowerLegLength = 0.16f;
        public const float PawRadius = 0.05f;
        const float k_HipX = 0.15f;
        const float k_HipY = -0.10f;
        const float k_HipZ = 0.28f;

        /// <summary>Height of the torso centre above the floor when standing with straight legs.</summary>
        public const float StandHeight = -k_HipY + UpperLegLength + LowerLegLength + PawRadius;

        public const int LegCount = 4;
        public const int JointAxisCount = 12;   // per leg: hip pitch, hip roll, knee pitch
        public const int SegmentCount = 8;      // per leg: upper, lower
        public const int JointActionSize = JointAxisCount + SegmentCount + 1;

        [Header("Steering")]
        public float runSpeed = 4.5f;
        public float sprintSpeed = 7f;
        [Tooltip("Fraction of the forward speed and acceleration available when moving backwards " +
            "(1: the same as forwards).")]
        public float backwardFactor = 0.75f;
        [Tooltip("Degrees per second at full turn input.")]
        public float turnSpeed = 220f;
        [Tooltip("m/s² the body uses to reach the commanded velocity.")]
        public float acceleration = 25f;

        [Header("Joints")]
        public float jointSpring = 600f;
        public float jointDamper = 30f;
        [Tooltip("Joint torque limit at full strength.")]
        public float jointMaxForce = 250f;
        [Tooltip("Yaw acceleration (rad/s²) of the turn-assist action. 0 disables it.")]
        public float yawAssist = 10f;
        [Tooltip("Training wheels: angular acceleration (rad/s² per radian of tilt) pulling the torso " +
            "upright. 0 is plain physics. Set per episode from TagRules.uprightAssist.")]
        public float uprightAssist;

        public class Leg
        {
            public string name;
            public bool front;
            public Transform upper;      // pivot at the hip
            public Transform lower;      // pivot at the knee
            public Rigidbody upperBody;
            public Rigidbody lowerBody;
            public ConfigurableJoint hip;
            public ConfigurableJoint knee;
            public GroundContact upperContact;
            public GroundContact lowerContact;
            public float hipLow;
            public float hipHigh;
            public float hipRoll;
            public float kneeLow;
            public float kneeHigh;
            public float upperStrength = 1f;
            public float lowerStrength = 1f;
        }

        public ControlMode Mode { get; private set; }
        public Rigidbody Torso { get; private set; }
        public Leg[] Legs { get; private set; }
        public GroundContact TorsoContact { get; private set; }
        public Collider[] Colliders { get; private set; }

        /// <summary>Where the head looks (visual only). Null looks straight ahead.</summary>
        public Transform LookTarget { get; set; }

        Rigidbody[] m_Bodies;
        Vector3[] m_RestPosition;
        Quaternion[] m_RestRotation;
        Transform m_HeadPivot;
        Transform m_Jaw;
        public bool IsBiting { get; private set; }
        public Vector3 MouthPosition => Torso.position + Torso.rotation * new Vector3(0f, .18f, .73f);

        public void SetBite(bool biting)
        {
            IsBiting = biting;
            m_Jaw.localPosition = new Vector3(0f, biting ? -.052f : -.075f, .23f);
        }
        Transform m_TailPivot;
        Transform m_EarLeft;
        Transform m_EarRight;
        Transform m_Tongue;
        Transform m_ItOrb;
        Transform m_ItRing;
        bool m_PointyEars;
        bool m_IsIt;
        bool m_Frozen;
        float m_GaitPhase;
        float m_TailPhase;
        float m_SmoothedSpeed;
        float m_Floor;
        SphereCollider m_TerrainFoot;
        bool m_TerrainMovement;
        readonly RaycastHit[] m_GroundHits = new RaycastHit[16];

        static readonly Color k_Dark = new Color(0.08f, 0.06f, 0.06f);
        static readonly Color k_Tongue = new Color(0.95f, 0.45f, 0.52f);
        static readonly Color k_Gold = new Color(1f, 0.8f, 0.25f);
        static readonly Color k_It = new Color(0.95f, 0.12f, 0.12f);

        // Physics-facing properties read the rigidbody pose, not the transform: with interpolation
        // on, transforms lag the simulation by up to a frame.
        public bool IsFallen =>
            Mode == ControlMode.Joints &&
            (Vector3.Dot(Torso.rotation * Vector3.up, Vector3.up) < 0.25f || TorsoContact.Touching);

        public Vector3 Position => Torso.position;

        public Vector3 Velocity => Torso.linearVelocity;

        public float YawRate => Torso.angularVelocity.y;

        /// <summary>The torso's forward direction flattened onto the floor plane.</summary>
        public Vector3 HeadingForward
        {
            get
            {
                var rotation = Torso.rotation;
                var forward = rotation * Vector3.forward;
                var f = Vector3.ProjectOnPlane(forward, Vector3.up);
                if (f.sqrMagnitude < 1e-4f)
                {
                    // Pointing straight up or down: use the back instead.
                    var up = rotation * Vector3.up;
                    f = Vector3.ProjectOnPlane(forward.y > 0f ? -up : up, Vector3.up);
                }
                return f.normalized;
            }
        }

        public void Build(ControlMode mode, DogSetup look, Collider floor, float floorHeight)
        {
            Mode = mode;
            m_PointyEars = look.pointyEars;
            m_Floor = floorHeight;

            var torsoGo = new GameObject("Torso");
            torsoGo.transform.SetParent(transform, false);
            Torso = torsoGo.AddComponent<Rigidbody>();
            Torso.interpolation = RigidbodyInterpolation.Interpolate;
            TorsoContact = torsoGo.AddComponent<GroundContact>();
            TorsoContact.Floor = floor;

            BuildBodyVisuals(torsoGo.transform, look);
            Legs = new[]
            {
                BuildLeg(torsoGo.transform, "FrontLeft", true, -1f, look),
                BuildLeg(torsoGo.transform, "FrontRight", true, 1f, look),
                BuildLeg(torsoGo.transform, "RearLeft", false, -1f, look),
                BuildLeg(torsoGo.transform, "RearRight", false, 1f, look),
            };

            var slippery = new PhysicsMaterial("DogBody")
            {
                dynamicFriction = 0f,
                staticFriction = 0f,
                frictionCombine = PhysicsMaterialCombine.Minimum,
                bounciness = 0f
            };
            var headCollider = new GameObject("HeadCollider").AddComponent<SphereCollider>();
            headCollider.transform.SetParent(torsoGo.transform, false);
            headCollider.center = new Vector3(0f, 0.27f, 0.5f);
            headCollider.radius = 0.16f;

            if (mode == ControlMode.Steering)
            {
                var body = torsoGo.AddComponent<CapsuleCollider>();
                body.direction = 2;
                body.radius = 0.19f;
                body.height = 0.85f;
                body.sharedMaterial = slippery;
                headCollider.sharedMaterial = slippery;
                Torso.mass = 10f;
                Torso.useGravity = false;
                Torso.linearDamping = 0f;
                Torso.angularDamping = 0f;
                Torso.constraints = RigidbodyConstraints.FreezePositionY |
                    RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
                AlignSteeringInertia();
                m_Bodies = new[] { Torso };
            }
            else
            {
                var body = torsoGo.AddComponent<BoxCollider>();
                body.size = new Vector3(0.34f, 0.3f, 0.8f);
                Torso.mass = 4.5f;
                ConfigureJointBody(Torso);
                BuildJointRig(floor);
            }

            // Rest pose relative to the torso, for exact resets.
            m_RestPosition = new Vector3[m_Bodies.Length];
            m_RestRotation = new Quaternion[m_Bodies.Length];
            for (var i = 0; i < m_Bodies.Length; i++)
            {
                m_RestPosition[i] = torsoGo.transform.InverseTransformPoint(m_Bodies[i].transform.position);
                m_RestRotation[i] = Quaternion.Inverse(torsoGo.transform.rotation) * m_Bodies[i].transform.rotation;
            }
        }

        void Start()
        {
            // The dog is built inactive, and ignoring collisions only sticks between active colliders.
            Colliders = GetComponentsInChildren<Collider>();
            for (var i = 0; i < Colliders.Length; i++)
            {
                for (var j = i + 1; j < Colliders.Length; j++)
                {
                    Physics.IgnoreCollision(Colliders[i], Colliders[j]);
                }
            }
        }

        void BuildBodyVisuals(Transform torso, DogSetup look)
        {
            var visual = Shapes.Pivot(torso, "Visual", Vector3.zero);
            var fur = look.furColor;
            var accent = look.accentColor;

            Shapes.Part(PrimitiveType.Capsule, visual, "Body", Vector3.zero, new Vector3(90f, 0f, 0f), new Vector3(0.36f, 0.43f, 0.33f), fur);
            Shapes.Part(PrimitiveType.Capsule, visual, "Belly", new Vector3(0f, -0.07f, -0.02f), new Vector3(90f, 0f, 0f), new Vector3(0.27f, 0.34f, 0.21f), accent);
            Shapes.Part(PrimitiveType.Sphere, visual, "Chest", new Vector3(0f, -0.04f, 0.27f), Vector3.zero, new Vector3(0.28f, 0.26f, 0.22f), accent);
            Shapes.Part(PrimitiveType.Capsule, visual, "Neck", new Vector3(0f, 0.12f, 0.36f), new Vector3(35f, 0f, 0f), new Vector3(0.2f, 0.14f, 0.2f), fur);
            Shapes.Part(PrimitiveType.Cylinder, visual, "Collar", new Vector3(0f, 0.1f, 0.35f), new Vector3(35f, 0f, 0f), new Vector3(0.235f, 0.022f, 0.235f), look.collarColor);
            Shapes.Part(PrimitiveType.Sphere, visual, "Charm", new Vector3(0f, 0.03f, 0.45f), Vector3.zero, Vector3.one * 0.05f, k_Gold);

            m_HeadPivot = Shapes.Pivot(visual, "Head", new Vector3(0f, 0.22f, 0.45f));
            Shapes.Part(PrimitiveType.Sphere, m_HeadPivot, "Skull", new Vector3(0f, 0.05f, 0.05f), Vector3.zero, new Vector3(0.32f, 0.3f, 0.32f), fur);
            Shapes.Part(PrimitiveType.Sphere, m_HeadPivot, "Muzzle", new Vector3(0f, -0.01f, 0.2f), Vector3.zero, new Vector3(0.17f, 0.14f, 0.22f), accent);
            m_Jaw = Shapes.Part(PrimitiveType.Sphere, m_HeadPivot, "Lower Jaw", new Vector3(0f, -.075f, .23f),
                Vector3.zero, new Vector3(.14f, .055f, .18f), accent);
            Shapes.Part(PrimitiveType.Sphere, m_HeadPivot, "Nose", new Vector3(0f, 0.035f, 0.305f), Vector3.zero, Vector3.one * 0.065f, k_Dark);
            m_Tongue = Shapes.Part(PrimitiveType.Capsule, m_HeadPivot, "Tongue", new Vector3(0f, -0.08f, 0.25f), new Vector3(70f, 0f, 0f), new Vector3(0.06f, 0.045f, 0.02f), k_Tongue);
            for (var s = -1; s <= 1; s += 2)
            {
                Shapes.Part(PrimitiveType.Sphere, m_HeadPivot, s < 0 ? "EyeLeft" : "EyeRight", new Vector3(0.075f * s, 0.1f, 0.165f), Vector3.zero, Vector3.one * 0.062f, k_Dark);
                Shapes.Part(PrimitiveType.Sphere, m_HeadPivot, "Sparkle", new Vector3(0.068f * s, 0.115f, 0.193f), Vector3.zero, Vector3.one * 0.02f, Color.white, false);

                Transform ear;
                if (look.pointyEars)
                {
                    ear = Shapes.Pivot(m_HeadPivot, s < 0 ? "EarLeft" : "EarRight", new Vector3(0.09f * s, 0.17f, 0.02f), new Vector3(0f, 0f, -12f * s));
                    Shapes.Part(PrimitiveType.Capsule, ear, "Flap", new Vector3(0f, 0.055f, 0f), Vector3.zero, new Vector3(0.09f, 0.072f, 0.045f), look.earColor);
                    Shapes.Part(PrimitiveType.Capsule, ear, "Inner", new Vector3(0f, 0.05f, 0.016f), Vector3.zero, new Vector3(0.045f, 0.045f, 0.02f), k_Tongue);
                }
                else
                {
                    ear = Shapes.Pivot(m_HeadPivot, s < 0 ? "EarLeft" : "EarRight", new Vector3(0.13f * s, 0.15f, 0.02f), new Vector3(0f, 0f, 15f * s));
                    Shapes.Part(PrimitiveType.Capsule, ear, "Flap", new Vector3(0.02f * s, -0.09f, 0f), Vector3.zero, new Vector3(0.07f, 0.11f, 0.13f), look.earColor);
                }
                if (s < 0)
                {
                    m_EarLeft = ear;
                }
                else
                {
                    m_EarRight = ear;
                }
            }

            m_TailPivot = Shapes.Pivot(visual, "Tail", new Vector3(0f, 0.08f, -0.4f), new Vector3(-40f, 0f, 0f));
            Shapes.Part(PrimitiveType.Capsule, m_TailPivot, "TailBase", new Vector3(0f, 0.1f, 0f), Vector3.zero, new Vector3(0.07f, 0.11f, 0.07f), fur);
            Shapes.Part(PrimitiveType.Sphere, m_TailPivot, "TailTip", new Vector3(0f, 0.2f, 0f), Vector3.zero, Vector3.one * 0.075f, accent);

            m_ItOrb = Shapes.Part(PrimitiveType.Sphere, torso, "ItMarker", new Vector3(0f, 0.75f, 0.3f), Vector3.zero, Vector3.one * 0.17f, k_It, false);
            m_ItRing = Shapes.Part(PrimitiveType.Cylinder, transform, "ItRing", Vector3.zero, Vector3.zero, new Vector3(1.2f, 0.004f, 1.2f), k_It, false);
            m_ItOrb.gameObject.SetActive(false);
            m_ItRing.gameObject.SetActive(false);
            m_Tongue.gameObject.SetActive(false);
        }

        Leg BuildLeg(Transform torso, string legName, bool front, float side, DogSetup look)
        {
            var leg = new Leg { name = legName, front = front };
            var hipPosition = new Vector3(k_HipX * side, k_HipY, front ? k_HipZ : -k_HipZ);
            leg.upper = Shapes.Pivot(torso, legName + "Upper", hipPosition);
            Shapes.Part(PrimitiveType.Capsule, leg.upper, "Thigh", new Vector3(0f, -0.07f, 0f), Vector3.zero, new Vector3(0.13f, 0.11f, 0.13f), look.furColor);
            leg.lower = Shapes.Pivot(leg.upper, legName + "Lower", new Vector3(0f, -UpperLegLength, 0f));
            Shapes.Part(PrimitiveType.Capsule, leg.lower, "Shin", new Vector3(0f, -0.08f, 0f), Vector3.zero, new Vector3(0.1f, 0.09f, 0.1f), look.furColor);
            Shapes.Part(PrimitiveType.Sphere, leg.lower, "Paw", new Vector3(0f, -LowerLegLength, 0.025f), Vector3.zero, new Vector3(0.12f, 0.1f, 0.15f), look.accentColor);

            // Limits in degrees. Positive pitch swings the paw backwards. Front knees fold the
            // paw back, rear knees fold it forward.
            leg.hipLow = -50f;
            leg.hipHigh = 50f;
            leg.hipRoll = 20f;
            leg.kneeLow = front ? -10f : -80f;
            leg.kneeHigh = front ? 80f : 10f;
            return leg;
        }

        void BuildJointRig(Collider floor)
        {
            var paw = new PhysicsMaterial("DogPaw")
            {
                dynamicFriction = 1f,
                staticFriction = 1f,
                frictionCombine = PhysicsMaterialCombine.Maximum,
                bounciness = 0f
            };
            var bodies = new List<Rigidbody> { Torso };
            foreach (var leg in Legs)
            {
                leg.upperBody = leg.upper.gameObject.AddComponent<Rigidbody>();
                leg.upperBody.mass = 1f;
                ConfigureJointBody(leg.upperBody);
                var thigh = leg.upper.gameObject.AddComponent<CapsuleCollider>();
                thigh.radius = 0.06f;
                thigh.height = UpperLegLength + 0.11f;
                thigh.center = new Vector3(0f, -UpperLegLength * 0.5f, 0f);
                leg.upperContact = leg.upper.gameObject.AddComponent<GroundContact>();
                leg.upperContact.Floor = floor;
                leg.hip = MakeJoint(leg.upper.gameObject, Torso, leg.hipLow, leg.hipHigh, leg.hipRoll);

                leg.lowerBody = leg.lower.gameObject.AddComponent<Rigidbody>();
                leg.lowerBody.mass = 0.6f;
                ConfigureJointBody(leg.lowerBody);
                var shin = leg.lower.gameObject.AddComponent<CapsuleCollider>();
                shin.radius = 0.045f;
                shin.height = LowerLegLength;
                shin.center = new Vector3(0f, -LowerLegLength * 0.5f, 0f);
                var pawCollider = leg.lower.gameObject.AddComponent<SphereCollider>();
                pawCollider.radius = PawRadius;
                pawCollider.center = new Vector3(0f, -LowerLegLength, 0f);
                pawCollider.sharedMaterial = paw;
                leg.lowerContact = leg.lower.gameObject.AddComponent<GroundContact>();
                leg.lowerContact.Floor = floor;
                leg.knee = MakeJoint(leg.lower.gameObject, leg.upperBody, leg.kneeLow, leg.kneeHigh, 0f);

                bodies.Add(leg.upperBody);
                bodies.Add(leg.lowerBody);
            }
            m_Bodies = bodies.ToArray();
        }

        static void ConfigureJointBody(Rigidbody rb)
        {
            rb.interpolation = RigidbodyInterpolation.Interpolate;
            rb.linearDamping = 0.05f;
            rb.angularDamping = 0.05f;
            rb.solverIterations = 12;
            rb.solverVelocityIterations = 4;
            rb.maxAngularVelocity = 20f;
        }

        ConfigurableJoint MakeJoint(GameObject child, Rigidbody parent, float low, float high, float roll)
        {
            var joint = child.AddComponent<ConfigurableJoint>();
            joint.connectedBody = parent;
            joint.anchor = Vector3.zero;
            joint.axis = Vector3.right;
            joint.secondaryAxis = Vector3.forward;
            joint.xMotion = ConfigurableJointMotion.Locked;
            joint.yMotion = ConfigurableJointMotion.Locked;
            joint.zMotion = ConfigurableJointMotion.Locked;
            joint.angularXMotion = ConfigurableJointMotion.Limited;
            joint.angularYMotion = roll > 0f ? ConfigurableJointMotion.Limited : ConfigurableJointMotion.Locked;
            joint.angularZMotion = ConfigurableJointMotion.Locked;
            // ConfigurableJoint measures angles opposite to the child's own rotation, so limits
            // (and targets, see ActuateJoints) are negated to keep "positive = paw backwards".
            joint.lowAngularXLimit = new SoftJointLimit { limit = -high };
            joint.highAngularXLimit = new SoftJointLimit { limit = -low };
            joint.angularYLimit = new SoftJointLimit { limit = roll };
            joint.rotationDriveMode = RotationDriveMode.Slerp;
            joint.slerpDrive = Drive(1f);
            joint.enableCollision = false;
            return joint;
        }

        JointDrive Drive(float strength01)
        {
            return new JointDrive
            {
                positionSpring = jointSpring,
                positionDamper = jointDamper,
                maximumForce = strength01 * jointMaxForce
            };
        }

        /// <summary>Teleports the dog to stand on <paramref name="floorPoint"/> facing
        /// <paramref name="yaw"/> degrees, at rest.</summary>
        public void Place(Vector3 floorPoint, float yaw)
        {
            var rotation = Quaternion.Euler(0f, yaw, 0f);
            var position = floorPoint + Vector3.up * (StandHeight + (Mode == ControlMode.Joints ? 0.02f : 0f));
            for (var i = 0; i < m_Bodies.Length; i++)
            {
                var rb = m_Bodies[i];
                var p = position + rotation * m_RestPosition[i];
                var r = rotation * m_RestRotation[i];
                rb.transform.SetPositionAndRotation(p, r);
                rb.position = p;
                rb.rotation = r;
                if (!rb.isKinematic)
                {
                    rb.linearVelocity = Vector3.zero;
                    rb.angularVelocity = Vector3.zero;
                }
            }
            if (Mode == ControlMode.Joints)
            {
                foreach (var leg in Legs)
                {
                    leg.hip.targetRotation = Quaternion.identity;
                    leg.knee.targetRotation = Quaternion.identity;
                    leg.hip.slerpDrive = Drive(1f);
                    leg.knee.slerpDrive = Drive(1f);
                    leg.upperStrength = leg.lowerStrength = 1f;
                    leg.upperContact.Clear();
                    leg.lowerContact.Clear();
                }
                Physics.SyncTransforms();
            }
            TorsoContact.Clear();
            m_GaitPhase = 0f;
            m_SmoothedSpeed = 0f;
        }

        public void SetGroundSurfaces(Collider[] surfaces)
        {
            foreach (var contact in GetComponentsInChildren<GroundContact>(true))
                contact.Surfaces = surfaces;
        }

        public void ApplyMudDrag(float deltaTime)
        {
            var damping = 1f - Mathf.Exp(-4f * deltaTime);
            foreach (var body in m_Bodies)
            {
                var velocity = body.linearVelocity;
                velocity.y = 0f;
                body.AddForce(-velocity * damping, ForceMode.VelocityChange);
            }
        }

        /// <summary>Use ground support for ramps, or retain the original flat movement.</summary>
        public void ConfigureTerrainMovement(bool enabled)
        {
            if (Mode != ControlMode.Steering)
            {
                return;
            }
            m_TerrainMovement = enabled;
            Torso.useGravity = enabled;
            Torso.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ |
                (enabled ? RigidbodyConstraints.None : RigidbodyConstraints.FreezePositionY);
            if (enabled && m_TerrainFoot == null)
            {
                m_TerrainFoot = Torso.gameObject.AddComponent<SphereCollider>();
                m_TerrainFoot.radius = 0.16f;
                m_TerrainFoot.center = new Vector3(0f, -StandHeight + m_TerrainFoot.radius, 0f);
                m_TerrainFoot.sharedMaterial = Torso.GetComponent<CapsuleCollider>().sharedMaterial;
            }
            if (m_TerrainFoot != null)
            {
                m_TerrainFoot.enabled = enabled;
            }
            AlignSteeringInertia();
        }

        void AlignSteeringInertia()
        {
            // Rotation constraints use inertia space. Asymmetric head/foot colliders otherwise
            // tilt its free yaw axis, so turning can pitch the whole body into the ground.
            Torso.ResetInertiaTensor();
            Torso.inertiaTensorRotation = Quaternion.identity;
        }

        /// <summary>Steering mode, once per physics step; move and turn are in [-1, 1].</summary>
        public void Steer(float move, float turn, float maxSpeed, float deltaTime)
        {
            var target = move >= 0f ? move * maxSpeed : move * maxSpeed * backwardFactor;
            var velocity = Torso.linearVelocity;
            var desired = HeadingForward * target;
            if (m_TerrainMovement)
            {
                var count = Physics.RaycastNonAlloc(Position, Vector3.down, m_GroundHits, StandHeight + 0.12f,
                    Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore);
                var nearest = float.PositiveInfinity;
                var normal = Vector3.up;
                for (var i = 0; i < count; i++)
                {
                    var hit = m_GroundHits[i];
                    if (hit.collider.attachedRigidbody == null && hit.normal.y > 0.7f && hit.distance < nearest)
                    {
                        nearest = hit.distance;
                        normal = hit.normal;
                    }
                }
                // Follow gentle slopes while grounded; keep gravity when walking off an edge.
                desired.y = float.IsPositiveInfinity(nearest) ? velocity.y :
                    -(normal.x * desired.x + normal.z * desired.z) / normal.y - 0.5f;
            }
            else
            {
                velocity.y = 0f;
            }
            var rate = move < 0f ? acceleration * backwardFactor : acceleration;
            var change = Vector3.ClampMagnitude(desired - velocity, rate * deltaTime);
            Torso.AddForce(change, ForceMode.VelocityChange);
            Torso.angularVelocity = new Vector3(0f, turn * turnSpeed * Mathf.Deg2Rad, 0f);
        }

        /// <summary>Joints mode, once per physics step. Layout (all in [-1, 1]): per leg
        /// (FL, FR, RL, RR) hip pitch, hip roll, knee pitch; then per leg upper and lower
        /// strength; then yaw assist.</summary>
        public void ActuateJoints(float[] action)
        {
            var i = 0;
            foreach (var leg in Legs)
            {
                var pitch = Scale(action[i++], leg.hipLow, leg.hipHigh);
                var roll = Scale(action[i++], -leg.hipRoll, leg.hipRoll);
                var knee = Scale(action[i++], leg.kneeLow, leg.kneeHigh);
                leg.hip.targetRotation = Quaternion.Euler(-pitch, -roll, 0f);
                leg.knee.targetRotation = Quaternion.Euler(-knee, 0f, 0f);
            }
            foreach (var leg in Legs)
            {
                leg.upperStrength = (Mathf.Clamp(action[i++], -1f, 1f) + 1f) * 0.5f;
                leg.lowerStrength = (Mathf.Clamp(action[i++], -1f, 1f) + 1f) * 0.5f;
                leg.hip.slerpDrive = Drive(leg.upperStrength);
                leg.knee.slerpDrive = Drive(leg.lowerStrength);
            }
            Torso.AddTorque(Vector3.up * (Mathf.Clamp(action[i], -1f, 1f) * yawAssist), ForceMode.Acceleration);

            if (uprightAssist > 0f)
            {
                // Spring towards upright plus critical damping of the tipping rate.
                var tilt = Vector3.Cross(Torso.rotation * Vector3.up, Vector3.up);
                var tipping = Torso.angularVelocity;
                tipping.y = 0f;
                Torso.AddTorque(tilt * uprightAssist - tipping * (2f * Mathf.Sqrt(uprightAssist)), ForceMode.Acceleration);
            }
        }

        /// <summary>Maps [-1, 0, 1] to [low, 0, high], so a zero action holds the rest pose.</summary>
        static float Scale(float a, float low, float high)
        {
            a = Mathf.Clamp(a, -1f, 1f);
            return a >= 0f ? a * high : -a * low;
        }

        /// <summary>Current hip pitch, hip roll and knee pitch of a leg in degrees, relative to the
        /// rest pose.</summary>
        public Vector3 JointAngles(Leg leg)
        {
            var hip = Wrap((Quaternion.Inverse(Torso.rotation) * leg.upperBody.rotation).eulerAngles);
            var knee = Wrap((Quaternion.Inverse(leg.upperBody.rotation) * leg.lowerBody.rotation).eulerAngles);
            return new Vector3(hip.x, hip.z, knee.x);
        }

        static Vector3 Wrap(Vector3 euler)
        {
            return new Vector3(Mathf.DeltaAngle(0f, euler.x), Mathf.DeltaAngle(0f, euler.y), Mathf.DeltaAngle(0f, euler.z));
        }

        public void SetRole(bool isIt, bool frozen)
        {
            m_IsIt = isIt;
            m_Frozen = frozen;
            m_ItRing.gameObject.SetActive(isIt);
            m_ItOrb.gameObject.SetActive(isIt);
            PlaceRing();
        }

        void PlaceRing()
        {
            var p = Torso.transform.position;
            m_ItRing.position = new Vector3(p.x,
                (m_TerrainMovement ? p.y - StandHeight : m_Floor) + 0.006f, p.z);
        }

        void Update()
        {
            // Headless players (batch mode) have nothing to animate for.
            if (Torso == null || Application.isBatchMode)
            {
                return;
            }
            var dt = Time.deltaTime;
            var velocity = Torso.linearVelocity;
            velocity.y = 0f;
            m_SmoothedSpeed = Mathf.Lerp(m_SmoothedSpeed, velocity.magnitude, 1f - Mathf.Exp(-10f * dt));
            var forwardSign = Vector3.Dot(velocity, HeadingForward) < -0.1f ? -1f : 1f;
            var turning = Mathf.Abs(Torso.angularVelocity.y) * 0.25f;
            var drive = Mathf.Clamp01(Mathf.Max(m_SmoothedSpeed / runSpeed, turning));

            if (Mode == ControlMode.Steering)
            {
                AnimateLegs(drive, forwardSign, dt);
            }

            // Tail: wags faster when excited (running, or being chased).
            var wagSpeed = Mathf.Lerp(m_IsIt ? 7f : 10f, 22f, drive);
            m_TailPhase += dt * wagSpeed;
            m_TailPivot.localRotation = Quaternion.Euler(-40f + 15f * drive, Mathf.Sin(m_TailPhase) * Mathf.Lerp(25f, 40f, drive), 0f);

            // Ears bounce with the stride.
            var bounce = Mathf.Sin(m_GaitPhase * 2f) * 12f * drive;
            if (m_PointyEars)
            {
                m_EarLeft.localRotation = Quaternion.Euler(-10f * drive, 0f, 12f + bounce * 0.3f);
                m_EarRight.localRotation = Quaternion.Euler(-10f * drive, 0f, -12f - bounce * 0.3f);
            }
            else
            {
                m_EarLeft.localRotation = Quaternion.Euler(-25f * drive, 0f, -15f - bounce);
                m_EarRight.localRotation = Quaternion.Euler(-25f * drive, 0f, 15f + bounce);
            }
            m_Tongue.gameObject.SetActive(!IsBiting && m_SmoothedSpeed > runSpeed * 0.8f);

            // Head turns towards the other dog.
            var yaw = 0f;
            if (!IsBiting && LookTarget != null)
            {
                var to = Torso.transform.InverseTransformPoint(LookTarget.position);
                yaw = Mathf.Clamp(Mathf.Atan2(to.x, to.z) * Mathf.Rad2Deg, -50f, 50f);
            }
            var look = Quaternion.Euler(-5f * drive, yaw, 0f);
            m_HeadPivot.localRotation = Quaternion.Slerp(m_HeadPivot.localRotation, look, 1f - Mathf.Exp(-6f * dt));

            if (m_IsIt)
            {
                var show = !m_Frozen || Mathf.Repeat(Time.time * 4f, 1f) < 0.5f;
                m_ItOrb.gameObject.SetActive(show);
                m_ItOrb.localPosition = new Vector3(0f, 0.78f + 0.05f * Mathf.Sin(Time.time * 4f), 0.3f);
            }
        }

        void LateUpdate()
        {
            if (Torso != null && m_ItRing.gameObject.activeSelf)
            {
                PlaceRing();
            }
        }

        void AnimateLegs(float drive, float forwardSign, float dt)
        {
            // Trot: diagonal pairs move together. Positive pitch swings a paw backwards.
            m_GaitPhase += dt * Mathf.Lerp(0f, 2f * Mathf.PI * 3.2f, drive);
            var amplitude = 38f * drive;
            var lift = 55f * drive;
            for (var i = 0; i < Legs.Length; i++)
            {
                var leg = Legs[i];
                var phase = m_GaitPhase + (i == 0 || i == 3 ? 0f : Mathf.PI);
                var pitch = amplitude * Mathf.Sin(phase) * forwardSign;
                var swing = Mathf.Max(0f, -Mathf.Cos(phase) * forwardSign);
                var knee = (leg.front ? 1f : -1f) * lift * swing;
                leg.upper.localRotation = Quaternion.Euler(pitch, 0f, 0f);
                leg.lower.localRotation = Quaternion.Euler(knee, 0f, 0f);
            }
        }
    }
}
