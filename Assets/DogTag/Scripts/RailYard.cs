using UnityEngine;

namespace DogTag
{
    /// <summary>One group of white fences and straight sliding-crate tracks.</summary>
    sealed class RailYard
    {
        /// <summary>Classic: two vertical tracks and a horizontal one, through gaps in an L-shaped
        /// fence (the Rail Yards test environment). Closed: two fenced rooms, one in this yard's
        /// corner and its mirror image across the arena's centre line, joined by the horizontal track,
        /// which enters each through the only gap in its fence; plus a bridge over the fences from
        /// this yard's room to the room below or above it (Closed Yards: four rooms, two bridges).</summary>
        public enum Style { Classic, Closed }

        /// <summary>How a track's rails end: butted against the crossing rails of the classic loop,
        /// or cut square.</summary>
        enum RailEnds { OuterCorner, InnerJoin, HorizontalCorner, Square }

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
        static readonly (Vector2 start, Vector2 end)[] k_ClassicFences =
        {
            (new Vector2(-.12f, .10f), new Vector2(-.12f, .268f)),
            (new Vector2(-.12f, .372f), new Vector2(-.12f, .50f)),
            (new Vector2(-.50f, .10f), new Vector2(-.44f, .10f)),
            (new Vector2(-.34f, .10f), new Vector2(-.29f, .10f)),
            (new Vector2(-.19f, .10f), new Vector2(-.12f, .10f))
        };
        static readonly (Vector2 start, Vector2 end, float spawnFraction, RailEnds ends)[] k_ClassicTracks =
        {
            (new Vector2(-.39f, -.32f), new Vector2(-.39f, .32f), .42f, RailEnds.OuterCorner),
            (new Vector2(-.24f, -.32f), new Vector2(-.24f, .32f), .8275f, RailEnds.InnerJoin),
            (new Vector2(-.39f, .32f), new Vector2(.39f, .32f), .88f, RailEnds.HorizontalCorner)
        };
        // Two rooms: this corner's, and its mirror image on the other side of the centre line. Each
        // fence is solid apart from the gap the horizontal track runs through, the room's doorway.
        static readonly (Vector2 start, Vector2 end)[] k_ClosedFences =
        {
            (new Vector2(-.12f, .10f), new Vector2(-.12f, .268f)),
            (new Vector2(-.12f, .372f), new Vector2(-.12f, .50f)),
            (new Vector2(-.50f, .10f), new Vector2(-.12f, .10f)),
            (new Vector2(.12f, .10f), new Vector2(.12f, .268f)),
            (new Vector2(.12f, .372f), new Vector2(.12f, .50f)),
            (new Vector2(.12f, .10f), new Vector2(.50f, .10f))
        };
        // The cart starts midway between the two doorways.
        static readonly (Vector2 start, Vector2 end, float spawnFraction, RailEnds ends)[] k_ClosedTracks =
        {
            (new Vector2(-.39f, .32f), new Vector2(.39f, .32f), .5f, RailEnds.Square)
        };
        // Closed style: a bridge along z from this corner's room over both fences into the room on
        // the other side of the z = 0 line. Fractions of the arena size, except the height, which
        // has to clear the 0.85 m fences. The ramps stop short of the track (z = .32).
        const float k_BridgeX = -.31f;
        const float k_BridgeHalfWidth = .0875f;
        const float k_BridgeDeckHalfLength = .11f;
        const float k_BridgeRampEnd = .28f;
        const float k_BridgeHeight = 1.2f;
        static readonly Color k_BridgeStone = new Color(0.49f, 0.55f, 0.57f);
        static readonly Color k_BridgeTrim = new Color(0.95f, 0.77f, 0.22f);
        static Mesh s_WedgeMesh;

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
        readonly (Vector2 start, Vector2 end)[] m_FenceLines;
        readonly (Vector2 start, Vector2 end, float spawnFraction, RailEnds ends)[] m_TrackLines;
        readonly BoxCollider[] m_Fences;
        readonly Crate[] m_Crates;
        readonly Transform m_Bridge;
        readonly Transform m_BridgeDeck;
        readonly Transform[] m_BridgeRamps = new Transform[2];
        readonly Transform[] m_BridgeTrims = new Transform[2];
        float m_Size;
        float m_CrateWidth;

        public Style YardStyle { get; }
        /// <summary>True when this yard has a bridge (Closed style), so dogs need ramp support.</summary>
        public bool HasBridge => m_Bridge != null;
        public bool Active => m_Root.gameObject.activeSelf;
        public void SetActive(bool active) => m_Root.gameObject.SetActive(active);

        public RailYard(Transform parent, PhysicsMaterial material, string name, bool oppositeCorner,
            Style style = Style.Classic)
        {
            YardStyle = style;
            m_FenceLines = style == Style.Closed ? k_ClosedFences : k_ClassicFences;
            m_TrackLines = style == Style.Closed ? k_ClosedTracks : k_ClassicTracks;
            m_Fences = new BoxCollider[m_FenceLines.Length];
            m_Crates = new Crate[m_TrackLines.Length];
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
            if (style == Style.Closed)
            {
                m_Bridge = Shapes.Pivot(m_Root, "Bridge", Vector3.zero);
                m_BridgeDeck = Part(m_Bridge, "Bridge Deck", k_BridgeStone);
                m_BridgeDeck.gameObject.AddComponent<BoxCollider>();
                for (var i = 0; i < 2; i++)
                {
                    var ramp = Shapes.Pivot(m_Bridge, "Bridge Ramp " + (i + 1), Vector3.zero);
                    ramp.gameObject.AddComponent<MeshFilter>().sharedMesh = WedgeMesh();
                    ramp.gameObject.AddComponent<MeshRenderer>().sharedMaterial = Shapes.Mat(k_BridgeStone);
                    var collider = ramp.gameObject.AddComponent<MeshCollider>();
                    collider.sharedMesh = WedgeMesh();
                    collider.convex = true;
                    m_BridgeRamps[i] = ramp;
                    m_BridgeTrims[i] = Shapes.Part(PrimitiveType.Cube, m_Bridge, "Bridge Edge " + (i + 1), Vector3.zero,
                        Vector3.zero, Vector3.one, k_BridgeTrim, false);
                }
            }
        }

        /// <summary>A unit ramp: full height (1) along its z = 0 edge, down to the ground at z = 1;
        /// x from -0.5 to 0.5. Scaled to each ramp's width, height and length.</summary>
        static Mesh WedgeMesh()
        {
            if (s_WedgeMesh != null) return s_WedgeMesh;
            s_WedgeMesh = new Mesh { name = "DogTag Bridge Ramp" };
            s_WedgeMesh.vertices = new[]
            {
                new Vector3(-.5f, 0f, 0f), new Vector3(.5f, 0f, 0f),
                new Vector3(-.5f, 1f, 0f), new Vector3(.5f, 1f, 0f),
                new Vector3(-.5f, 0f, 1f), new Vector3(.5f, 0f, 1f)
            };
            // The same faces as DogTagTerrain's ramp wedge.
            s_WedgeMesh.triangles = new[]
            {
                2, 4, 3, 3, 4, 5,
                0, 1, 4, 1, 5, 4,
                0, 2, 1, 1, 2, 3,
                0, 4, 2, 1, 3, 5
            };
            s_WedgeMesh.RecalculateNormals();
            s_WedgeMesh.RecalculateBounds();
            return s_WedgeMesh;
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
                var (start, end) = m_FenceLines[i];
                Line(m_Fences[i].transform, Point(start), Point(end), .85f, k_FenceThickness, .425f);
            }
            for (var i = 0; i < m_Crates.Length; i++)
            {
                var crate = m_Crates[i];
                var (start, end, spawnFraction, ends) = m_TrackLines[i];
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
                    if (ends == RailEnds.InnerJoin)
                    {
                        // Both ends of the inner track meet the loop's inward-facing rails.
                        var inset = direction * (railOffset.magnitude + railHalf);
                        Line(crate.rails[side], from + offset + inset,
                            to + offset - inset, .026f, k_RailThickness, .054f);
                    }
                    else if (ends == RailEnds.Square)
                    {
                        Line(crate.rails[side], from + offset, to + offset, .026f, k_RailThickness, .054f);
                    }
                    else
                    {
                        // Butt the vertical and horizontal rails together at each corner.
                        var extension = -sign * railOffset.magnitude +
                            (ends == RailEnds.OuterCorner ? -railHalf : railHalf);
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
            if (m_Bridge != null)
            {
                var halfWidth = k_BridgeHalfWidth * size;
                var deckHalf = k_BridgeDeckHalfLength * size;
                m_Bridge.localPosition = Point(new Vector2(k_BridgeX, 0f));
                m_BridgeDeck.localPosition = Vector3.up * (k_BridgeHeight * .5f);
                m_BridgeDeck.localScale = new Vector3(2f * halfWidth, k_BridgeHeight, 2f * deckHalf);
                for (var i = 0; i < 2; i++)
                {
                    var side = i == 0 ? 1f : -1f;
                    m_BridgeRamps[i].localPosition = Vector3.forward * (side * deckHalf);
                    m_BridgeRamps[i].localRotation = Quaternion.Euler(0f, i * 180f, 0f);
                    m_BridgeRamps[i].localScale = new Vector3(2f * halfWidth, k_BridgeHeight,
                        (k_BridgeRampEnd - k_BridgeDeckHalfLength) * size);
                    m_BridgeTrims[i].localPosition = new Vector3(side * (halfWidth - .07f), k_BridgeHeight + .005f, 0f);
                    m_BridgeTrims[i].localScale = new Vector3(.1f, .01f, 2f * deckHalf);
                }
            }
            Reset();
        }

        /// <summary>Within <paramref name="clearance"/> of the bridge's footprint (deck and ramps),
        /// in this yard's mirrored coordinates (metres).</summary>
        bool NearBridge(Vector2 point, float clearance) => m_Bridge != null &&
            Mathf.Abs(point.x - k_BridgeX * m_Size) < k_BridgeHalfWidth * m_Size + clearance &&
            Mathf.Abs(point.y) < k_BridgeRampEnd * m_Size + clearance;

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
            foreach (var fence in m_FenceLines)
            {
                if (NearSegment(point, fence, m_Size, clearance + k_FenceThickness * .5f))
                {
                    return true;
                }
            }
            foreach (var track in m_TrackLines)
            {
                if (NearSegment(point, (track.start, track.end), m_Size, clearance + m_CrateWidth * .71f))
                {
                    return true;
                }
            }
            return NearBridge(point, clearance);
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
            if (NearBridge(point, clearance))
                return true;
            foreach (var fence in m_FenceLines)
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

        /// <summary>Updates <paramref name="nearest"/> with the closest handle (world position, as
        /// biting measures it) if it is nearer to <paramref name="from"/> than
        /// <paramref name="distanceSquared"/>, measured on the ground plane.</summary>
        public void NearestHandle(Vector3 from, ref Vector3 nearest, ref float distanceSquared)
        {
            foreach (var crate in m_Crates)
            {
                foreach (var grip in crate.handles)
                {
                    var position = GripPosition(crate, grip);
                    var offset = position - from;
                    offset.y = 0f;
                    if (offset.sqrMagnitude < distanceSquared)
                    {
                        distanceSquared = offset.sqrMagnitude;
                        nearest = position;
                    }
                }
            }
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
