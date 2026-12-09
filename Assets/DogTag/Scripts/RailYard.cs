using UnityEngine;

namespace DogTag
{
    /// <summary>One group of white fences and straight sliding-crate tracks.</summary>
    sealed class RailYard
    {
        const float k_FenceThickness = 0.16f;
        const int k_SleeperCount = 16;
        const float k_RailThickness = .062f;
        static readonly Color k_FenceColor = new Color(0.97f, 0.97f, 0.95f);
        static readonly Color k_WoodLight = new Color(.49f, .31f, .16f);
        static readonly Color k_WoodDark = new Color(.40f, .24f, .12f);
        static readonly Color k_Steel = new Color(.53f, .57f, .60f);
        static readonly Color k_CartMetal = new Color(.34f, .38f, .42f);
        static readonly Color k_CartDark = new Color(.17f, .20f, .23f);
        static readonly Color k_HandleColor = new Color(0.91f, 0.77f, 0.42f);
        static readonly (Vector2 start, Vector2 end)[] k_Fences =
        {
            (new Vector2(-.12f, .10f), new Vector2(-.12f, .268f)),
            (new Vector2(-.12f, .372f), new Vector2(-.12f, .50f)),
            (new Vector2(-.50f, .10f), new Vector2(-.44f, .10f)),
            (new Vector2(-.34f, .10f), new Vector2(-.29f, .10f)),
            (new Vector2(-.19f, .10f), new Vector2(-.12f, .10f))
        };
        static readonly (Vector2 start, Vector2 end, float spawnFraction)[] k_Tracks =
        {
            (new Vector2(-.39f, -.32f), new Vector2(-.39f, .32f), .42f),
            (new Vector2(-.24f, -.32f), new Vector2(-.24f, .32f), .8275f),
            (new Vector2(-.39f, .32f), new Vector2(.39f, .32f), .88f)
        };

        sealed class Crate
        {
            public Rigidbody body;
            public ConfigurableJoint stop;
            public BoxCollider collider;
            public readonly Transform[] handles = new Transform[2];
            public Transform cart;
            public readonly Transform[] rails = new Transform[2];
            public readonly Transform[] sleepers = new Transform[k_SleeperCount];
            public Vector3 start;
            public Vector3 axis;
            public float length;
            public float spawnFraction;
            public DogBody holder;
            public Transform grip;
        }

        readonly Transform m_Root;
        readonly float m_Orientation;
        readonly BoxCollider[] m_Fences = new BoxCollider[k_Fences.Length];
        readonly Crate[] m_Crates = new Crate[k_Tracks.Length];
        float m_Size;
        float m_CrateWidth;

        public bool Active => m_Root.gameObject.activeSelf;
        public void SetActive(bool active) => m_Root.gameObject.SetActive(active);

        public RailYard(Transform parent, PhysicsMaterial material, string name, bool oppositeCorner)
        {
            m_Root = Shapes.Pivot(parent, name, Vector3.zero);
            m_Orientation = oppositeCorner ? -1f : 1f;
            for (var i = 0; i < m_Fences.Length; i++)
            {
                var part = Part(m_Root, "White Fence " + (i + 1), k_FenceColor);
                m_Fences[i] = part.gameObject.AddComponent<BoxCollider>();
                m_Fences[i].sharedMaterial = material;
            }
            for (var i = 0; i < m_Crates.Length; i++)
            {
                var root = Shapes.Pivot(m_Root, "Minecart " + (i + 1), Vector3.zero);
                var crate = new Crate { body = root.gameObject.AddComponent<Rigidbody>() };
                crate.body.mass = 2.8f;
                crate.body.useGravity = false;
                crate.body.linearDamping = 4f;
                crate.body.interpolation = RigidbodyInterpolation.Interpolate;
                crate.body.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
                crate.stop = root.gameObject.AddComponent<ConfigurableJoint>();
                crate.stop.autoConfigureConnectedAnchor = false;
                crate.stop.xMotion = ConfigurableJointMotion.Limited;
                crate.collider = root.gameObject.AddComponent<BoxCollider>();
                crate.collider.sharedMaterial = material;
                crate.cart = BuildCart(root);
                for (var side = 0; side < crate.handles.Length; side++)
                {
                    crate.handles[side] = Part(root, "Bite Handle " + (side + 1), k_HandleColor);
                    crate.rails[side] = Part(m_Root, $"Track {i + 1} Rail {side + 1}", k_Steel);
                }
                for (var j = 0; j < crate.sleepers.Length; j++)
                {
                    var wood = j % 3 == 0 ? k_WoodDark : k_WoodLight;
                    crate.sleepers[j] = Part(m_Root, $"Track {i + 1} Sleeper {j + 1}", wood);
                }
                m_Crates[i] = crate;
            }
        }

        static Transform Part(Transform parent, string name, Color color) =>
            Shapes.Part(PrimitiveType.Cube, parent, name, Vector3.zero, Vector3.zero, Vector3.one, color);

        static Transform BuildCart(Transform root)
        {
            var cart = Shapes.Pivot(root, "Cart Body", Vector3.zero);
            Shapes.Part(PrimitiveType.Cube, cart, "Dark Cart Bed", new Vector3(0f, -.16f, 0f),
                Vector3.zero, new Vector3(.90f, .16f, .92f), k_CartDark);
            for (var side = -1; side <= 1; side += 2)
            {
                Shapes.Part(PrimitiveType.Cube, cart, "Side Panel", new Vector3(side * .43f, .035f, 0f),
                    Vector3.zero, new Vector3(.13f, .42f, .98f), k_CartMetal);
                Shapes.Part(PrimitiveType.Cube, cart, "End Panel", new Vector3(0f, .035f, side * .43f),
                    Vector3.zero, new Vector3(.74f, .42f, .13f), k_CartMetal);
                Shapes.Part(PrimitiveType.Cube, cart, "Side Rim", new Vector3(side * .435f, .255f, 0f),
                    Vector3.zero, new Vector3(.15f, .065f, 1f), k_Steel);
                Shapes.Part(PrimitiveType.Cube, cart, "End Rim", new Vector3(0f, .255f, side * .435f),
                    Vector3.zero, new Vector3(.73f, .065f, .15f), k_Steel);
                for (var axle = -1; axle <= 1; axle += 2)
                {
                    Shapes.Part(PrimitiveType.Cube, cart, "Block Wheel", new Vector3(side * .36f, -.28f, axle * .29f),
                        Vector3.zero, new Vector3(.16f, .19f, .20f), k_CartDark);
                }
            }
            return cart;
        }

        Vector3 Point(Vector2 point) => new Vector3(point.x, 0f, point.y) * (m_Size * m_Orientation);

        static void Line(Transform part, Vector3 from, Vector3 to, float height, float thickness, float elevation)
        {
            part.localPosition = (from + to) * 0.5f + Vector3.up * elevation;
            part.localRotation = Quaternion.LookRotation(to - from);
            part.localScale = new Vector3(thickness, height, Vector3.Distance(from, to));
        }

        public void Layout(float size)
        {
            m_Size = size;
            m_CrateWidth = Mathf.Min(size * 0.065f, 1.12f);
            for (var i = 0; i < m_Fences.Length; i++)
            {
                var (start, end) = k_Fences[i];
                Line(m_Fences[i].transform, Point(start), Point(end), .85f, k_FenceThickness, .425f);
            }
            for (var i = 0; i < m_Crates.Length; i++)
            {
                var crate = m_Crates[i];
                var (start, end, spawnFraction) = k_Tracks[i];
                var from = Point(start);
                var to = Point(end);
                var direction = (to - from).normalized;
                crate.start = m_Root.TransformPoint(from + Vector3.up * .43f);
                crate.axis = m_Root.TransformDirection(direction);
                crate.length = Vector3.Distance(from, to);
                crate.spawnFraction = spawnFraction;
                crate.stop.axis = direction;
                crate.stop.secondaryAxis = Vector3.up;
                crate.stop.connectedAnchor = crate.start + crate.axis * (crate.length * .5f);
                crate.stop.linearLimit = new SoftJointLimit { limit = crate.length * .5f, contactDistance = .02f };
                crate.body.constraints = RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezeRotation |
                    (direction.x != 0f ? RigidbodyConstraints.FreezePositionZ : RigidbodyConstraints.FreezePositionX);
                crate.collider.size = new Vector3(m_CrateWidth, .86f, m_CrateWidth);
                crate.cart.localScale = new Vector3(m_CrateWidth, 1f, m_CrateWidth);
                crate.cart.localRotation = Quaternion.LookRotation(direction);
                var railOffset = Vector3.Cross(Vector3.up, direction) * (m_CrateWidth * .36f);
                for (var side = 0; side < crate.handles.Length; side++)
                {
                    var handle = crate.handles[side];
                    var sign = side == 0 ? -1f : 1f;
                    handle.localPosition = direction * (sign * (m_CrateWidth * .5f + .085f)) +
                        Vector3.up * .22f;
                    handle.localRotation = Quaternion.LookRotation(direction);
                    handle.localScale = new Vector3(.28f, .09f, .16f);
                    var offset = railOffset * sign;
                    var railHalf = k_RailThickness * .5f;
                    if (i == 1)
                    {
                        // Both ends of the inner track meet the loop's inward-facing rails.
                        var inset = direction * (railOffset.magnitude + railHalf);
                        Line(crate.rails[side], from + offset + inset,
                            to + offset - inset, .026f, k_RailThickness, .054f);
                    }
                    else
                    {
                        // Butt the vertical and horizontal rails together at each corner.
                        var extension = -sign * railOffset.magnitude + (i == 0 ? -railHalf : railHalf);
                        Line(crate.rails[side], from + offset - direction * extension,
                            to + offset + direction * extension, .026f, k_RailThickness, .054f);
                    }
                }
                var halfTie = railOffset.normalized * (m_CrateWidth * .58f);
                var cornerInset = m_CrateWidth * .66f;
                for (var j = 0; j < crate.sleepers.Length; j++)
                {
                    var center = from + direction * Mathf.Lerp(cornerInset, crate.length - cornerInset,
                        (float)j / (k_SleeperCount - 1));
                    Line(crate.sleepers[j], center - halfTie, center + halfTie, .04f, .18f, .02f);
                }
            }
            Reset();
        }

        public void Reset()
        {
            foreach (var crate in m_Crates)
            {
                Release(crate);
                var spawn = crate.start + crate.axis * (crate.length * crate.spawnFraction);
                crate.body.transform.position = spawn;
                if (Application.isPlaying)
                {
                    crate.body.position = spawn;
                    crate.body.linearVelocity = Vector3.zero;
                    crate.body.angularVelocity = Vector3.zero;
                }
            }
        }

        static bool NearSegment(Vector2 point, (Vector2 start, Vector2 end) line, float size, float clearance)
        {
            var offset = point - line.start * size;
            var segment = (line.end - line.start) * size;
            var t = Mathf.Clamp01(Vector2.Dot(offset, segment) / segment.sqrMagnitude);
            return (offset - segment * t).sqrMagnitude <= clearance * clearance;
        }

        public bool Overlaps(Vector3 local, float clearance)
        {
            var point = new Vector2(local.x, local.z) * m_Orientation;
            foreach (var fence in k_Fences)
            {
                if (NearSegment(point, fence, m_Size, clearance + k_FenceThickness * .5f))
                {
                    return true;
                }
            }
            foreach (var track in k_Tracks)
            {
                if (NearSegment(point, (track.start, track.end), m_Size, clearance + m_CrateWidth * .71f))
                {
                    return true;
                }
            }
            return false;
        }

        public bool IsCrate(Rigidbody body)
        {
            foreach (var crate in m_Crates)
            {
                if (crate.body == body)
                {
                    return true;
                }
            }
            return false;
        }

        public bool BlocksSpawn(Vector3 local, float clearance)
        {
            var point = new Vector2(local.x, local.z) * m_Orientation;
            foreach (var fence in k_Fences)
            {
                if (NearSegment(point, fence, m_Size, clearance + k_FenceThickness * .5f))
                    return true;
            }
            foreach (var crate in m_Crates)
            {
                var center = m_Root.InverseTransformPoint(crate.body.position);
                var offset = local - center;
                if (Mathf.Abs(offset.x) < m_CrateWidth * .5f + clearance &&
                    Mathf.Abs(offset.z) < m_CrateWidth * .5f + clearance)
                    return true;
            }
            return false;
        }

        public bool BlocksTag(Ray ray, float distance)
        {
            foreach (var fence in m_Fences)
            {
                if (fence.Raycast(ray, out _, distance))
                {
                    return true;
                }
            }
            foreach (var crate in m_Crates)
            {
                if (crate.collider.Raycast(ray, out _, distance))
                {
                    return true;
                }
            }
            return false;
        }

        static void Release(Crate crate)
        {
            if (crate.holder != null)
            {
                crate.holder.SetBite(false);
            }
            crate.holder = null;
            crate.grip = null;
        }

        static Vector3 GripPosition(Crate crate, Transform grip) =>
            crate.body.position + crate.body.rotation * grip.localPosition;

        public void SetBite(DogBody dog, bool requested)
        {
            Crate closest = null;
            Transform handle = null;
            var reachSquared = .38f * .38f;
            var mouth = dog.MouthPosition;
            foreach (var crate in m_Crates)
            {
                if (crate.holder == dog)
                {
                    if (!requested)
                    {
                        Release(crate);
                    }
                    return;
                }
                if (!requested || crate.holder != null || dog.IsBiting)
                {
                    continue;
                }
                var towardCrate = crate.body.position - dog.Position;
                towardCrate.y = 0f;
                if (Vector3.Dot(dog.HeadingForward, towardCrate.normalized) < .5f)
                {
                    continue;
                }
                foreach (var grip in crate.handles)
                {
                    var distance = (GripPosition(crate, grip) - mouth).sqrMagnitude;
                    if (distance < reachSquared)
                    {
                        reachSquared = distance;
                        closest = crate;
                        handle = grip;
                    }
                }
            }
            if (closest != null)
            {
                closest.holder = dog;
                closest.grip = handle;
                dog.SetBite(true);
            }
        }

        public void Step(float dt)
        {
            foreach (var crate in m_Crates)
            {
                var along = Vector3.Dot(crate.body.position - crate.start, crate.axis);
                var position = Mathf.Clamp(along, 0f, crate.length);
                if (along != position)
                {
                    crate.body.position = crate.start + crate.axis * position;
                }

                var speed = Vector3.Dot(crate.body.linearVelocity, crate.axis);
                if (crate.holder != null)
                {
                    var offset = crate.holder.MouthPosition - GripPosition(crate, crate.grip);
                    if (offset.sqrMagnitude > .72f * .72f)
                    {
                        Release(crate);
                    }
                    else
                    {
                        var desiredSpeed = Mathf.Clamp(Vector3.Dot(offset, crate.axis) * 12f, -3f, 3f);
                        speed = Mathf.MoveTowards(speed, desiredSpeed, 22f * dt);
                    }
                }
                crate.body.linearVelocity = crate.axis *
                    Mathf.Clamp(speed, -position / dt, (crate.length - position) / dt);
            }
        }
    }
}
