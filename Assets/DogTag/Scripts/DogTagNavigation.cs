using System.Collections.Generic;
using UnityEngine;
using UnityEngine.AI;

namespace DogTag
{
    /// <summary>Navigation for the fixed scripted baseline only; never drives Python actions.</summary>
    public class DogTagNavigation : MonoBehaviour
    {
        const int MudArea = 3;
        const float BodyClearance = 0.7f;
        const float BodyHeight = 1.1f;
        NavMeshData m_Data;
        NavMeshDataInstance m_Instance;
        NavMeshQueryFilter m_Filter;
        TagArena m_Arena;
        NavMeshPath m_Candidate;
        readonly List<NavMeshLinkInstance> m_DropLinks = new List<NavMeshLinkInstance>();
        readonly List<DropRoute> m_DropRoutes = new List<DropRoute>();
        readonly Collider[] m_ClearanceHits = new Collider[64];
        readonly RaycastHit[] m_GroundHits = new RaycastHit[64];

        public struct DropRoute
        {
            public Vector3 start;
            public Vector3 end;
        }

        public sealed class DropTraversal
        {
            public bool active;
            public Vector3 destination;
            public float elapsed;
            public bool hasExit;
            public Vector3 exit;
            public Vector3 flightAim;

            public void Reset()
            {
                active = false;
                elapsed = 0f;
                hasExit = false;
            }
        }

        public sealed class RouteProgress
        {
            public Vector3 goal;
            public Vector3[] corners;
            public int next;

            public void Reset()
            {
                corners = null;
                next = 1;
            }
        }

        public IReadOnlyList<DropRoute> DropRoutes => m_DropRoutes;

        public void Rebuild(TagArena arena)
        {
            Clear();
            m_Arena = arena;
            if (arena.Env.Mode != ControlMode.Steering) return;
            Physics.SyncTransforms();
            var sources = new List<NavMeshBuildSource>();
            NavMeshBuilder.CollectSources(arena.transform, Physics.DefaultRaycastLayers,
                NavMeshCollectGeometry.PhysicsColliders, 0, new List<NavMeshBuildMarkup>(), sources);
            sources.RemoveAll(source => source.component is Collider collider &&
                (!collider.enabled || !collider.gameObject.activeInHierarchy ||
                    collider.attachedRigidbody != null || collider.isTrigger));
            arena.Terrain.AddMudNavigationAreas(sources, MudArea);
            var settings = NavMesh.GetSettingsByIndex(0);
            settings.agentRadius = BodyClearance + 0.05f;
            settings.agentHeight = 0.9f;
            settings.agentClimb = 0.15f;
            settings.agentSlope = 30f;
            settings.overrideVoxelSize = true;
            settings.voxelSize = 0.08f;
            settings.minRegionArea = 0.1f;
            var size = arena.Rules.arenaSize;
            var bounds = new Bounds(Vector3.up * 2f, new Vector3(size + 2f, 8f, size + 2f));
            m_Data = NavMeshBuilder.BuildNavMeshData(settings, sources, bounds, arena.Center, Quaternion.identity);
            if (m_Data == null) return;
            m_Instance = NavMesh.AddNavMeshData(m_Data);
            m_Filter = new NavMeshQueryFilter { agentTypeID = settings.agentTypeID, areaMask = NavMesh.AllAreas };
            m_Filter.SetAreaCost(MudArea, 1f / Mathf.Clamp(arena.Rules.mudSpeedMultiplier, 0.2f, 1f));
            BuildSideDrops();
        }

        void BuildSideDrops()
        {
            if (!m_Arena.Rules.platformEnabled || !m_Arena.Rules.platformSideDrops) return;
            var terrain = m_Arena.Terrain;
            for (var side = -1; side <= 1; side += 2)
            {
                for (var lane = -1; lane <= 1; lane++)
                {
                    var z = lane * terrain.DeckLength * 0.2f;
                    var start = terrain.PlatformCenter + new Vector3(side * (terrain.PlatformWidth * 0.5f - 0.6f),
                        terrain.PlatformHeight, z);
                    var landing = terrain.PlatformCenter + new Vector3(side * (terrain.PlatformWidth * 0.5f + 1.1f), 0f, z);
                    if (!TrySafeDrop(start, landing, Vector3.right * side, out var route)) continue;
                    var link = NavMesh.AddLink(new NavMeshLinkData
                    {
                        startPosition = route.start,
                        endPosition = route.end,
                        bidirectional = false,
                        width = 0f,
                        costModifier = -1f,
                        area = terrain.IsMud(route.end + Vector3.up * DogBody.StandHeight) ? MudArea : 0,
                        agentTypeID = m_Filter.agentTypeID
                    });
                    if (!link.valid) continue;
                    m_DropLinks.Add(link);
                    m_DropRoutes.Add(route);
                }
            }
        }

        /// <summary>Checks static geometry only; mud and opponent positions are strategic risks.</summary>
        public bool TrySafeDrop(Vector3 start, Vector3 landing, Vector3 outward, out DropRoute route)
        {
            route = default;
            if (!m_Instance.valid) return false;
            var local = landing - m_Arena.Center;
            var limit = m_Arena.Rules.arenaSize * 0.5f - BodyClearance - 0.2f;
            if (Mathf.Abs(local.x) > limit || Mathf.Abs(local.z) > limit) return false;
            var origin = new Vector3(landing.x, start.y + 1f, landing.z);
            var count = Physics.RaycastNonAlloc(origin, Vector3.down, m_GroundHits,
                Mathf.Max(0f, origin.y - m_Arena.FloorY) + 1f,
                Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore);
            if (count == m_GroundHits.Length) return false;
            var nearest = float.PositiveInfinity;
            var ground = default(RaycastHit);
            for (var i = 0; i < count; i++)
            {
                var hit = m_GroundHits[i];
                if (hit.collider.attachedRigidbody != null || hit.distance >= nearest) continue;
                nearest = hit.distance;
                ground = hit;
            }
            if (ground.collider != m_Arena.GroundCollider || ground.normal.y < 0.95f) return false;
            landing = ground.point;
            var drop = start.y - landing.y;
            if (drop < 0.25f || drop > m_Arena.Rules.maxDropHeight) return false;
            if (!NavMesh.SamplePosition(start, out var upper, 0.3f, m_Filter) ||
                Mathf.Abs(upper.position.y - start.y) > 0.15f ||
                !NavMesh.SamplePosition(landing, out var lower, 0.25f, m_Filter) ||
                Mathf.Abs(lower.position.y - landing.y) > 0.12f) return false;

            // Clearance above the deck exit and in the full descent volume beyond its side.
            var highEnd = new Vector3(landing.x, start.y, landing.z);
            if (!ClearVolume(upper.position, highEnd, start.y, start.y + BodyHeight)) return false;
            var edge = m_Arena.Terrain.PlatformCenter + new Vector3(
                Mathf.Sign(outward.x) * (m_Arena.Terrain.PlatformWidth * 0.5f + BodyClearance + 0.05f),
                0f, landing.z - m_Arena.Terrain.PlatformCenter.z);
            if (!ClearVolume(edge, landing, landing.y, start.y + BodyHeight)) return false;
            if (!HasGroundExit(lower.position, outward)) return false;
            route = new DropRoute { start = upper.position, end = lower.position };
            return true;
        }

        bool HasGroundExit(Vector3 landing, Vector3 outward)
        {
            return TryGroundExit(landing, outward, out _);
        }

        bool TryGroundExit(Vector3 landing, Vector3 outward, out Vector3 exit)
        {
            exit = landing;
            var tangent = Vector3.Cross(Vector3.up, outward);
            foreach (var direction in new[] { outward, tangent, -tangent })
            {
                var destination = landing + direction * 1.1f;
                if (!NavMesh.SamplePosition(destination, out var hit, 0.2f, m_Filter) ||
                    Mathf.Abs(hit.position.y - landing.y) > 0.12f) continue;
                if (!NavMesh.Raycast(landing, hit.position, out _, m_Filter) &&
                    ClearVolume(landing, hit.position, landing.y, landing.y + BodyHeight))
                {
                    exit = hit.position;
                    return true;
                }
            }
            return false;
        }

        bool ClearVolume(Vector3 from, Vector3 to, float bottom, float top)
        {
            var low = Vector3.Min(from, to) - new Vector3(BodyClearance, 0f, BodyClearance);
            var high = Vector3.Max(from, to) + new Vector3(BodyClearance, 0f, BodyClearance);
            low.y = bottom + 0.03f;
            high.y = top;
            var count = Physics.OverlapBoxNonAlloc((low + high) * 0.5f, (high - low) * 0.5f,
                m_ClearanceHits, Quaternion.identity, Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore);
            if (count == m_ClearanceHits.Length) return false;
            for (var i = 0; i < count; i++)
            {
                var collider = m_ClearanceHits[i];
                if (collider.attachedRigidbody == null && collider != m_Arena.GroundCollider) return false;
            }
            return true;
        }

        public bool FindPath(Vector3 bodyPosition, Vector3 targetBodyPosition, NavMeshPath path)
        {
            if (!m_Instance.valid) return false;
            var foot = bodyPosition - Vector3.up * DogBody.StandHeight;
            var target = targetBodyPosition - Vector3.up * DogBody.StandHeight;
            return NavMesh.SamplePosition(foot, out var start, 0.9f, m_Filter) &&
                NavMesh.SamplePosition(target, out var end, 1.2f, m_Filter) &&
                NavMesh.CalculatePath(start.position, end.position, m_Filter, path) &&
                path.status == NavMeshPathStatus.PathComplete;
        }

        public bool Direction(Vector3 bodyPosition, Vector3 target, NavMeshPath path,
            DropTraversal traversal, RouteProgress progress, out Vector3 desired)
        {
            desired = Vector3.zero;
            if (traversal.active)
            {
                traversal.elapsed += m_Arena.Env.DecisionPeriod * Time.fixedDeltaTime;
                desired = (traversal.hasExit ? traversal.flightAim : traversal.destination) - bodyPosition;
                desired.y = 0f;
                var grounded = bodyPosition.y - DogBody.StandHeight <= traversal.destination.y + 0.12f;
                if (grounded && traversal.hasExit)
                {
                    desired = traversal.exit - bodyPosition;
                    desired.y = 0f;
                }
                if (traversal.elapsed > 3f)
                {
                    traversal.Reset();
                    progress?.Reset();
                }
                else if (grounded && desired.magnitude < (traversal.hasExit ? 0.45f : 0.65f))
                {
                    traversal.Reset();
                    progress?.Reset();
                }
                else return true;
            }
            Vector3[] corners;
            var next = 1;
            if (progress != null && progress.corners != null && Vector3.Distance(progress.goal, target) < 0.25f)
            {
                corners = progress.corners;
                next = progress.next;
            }
            else
            {
                if (!FindPath(bodyPosition, target, path))
                {
                    progress?.Reset();
                    return false;
                }
                corners = path.corners;
                if (progress != null)
                {
                    progress.corners = corners;
                    progress.goal = target;
                    progress.next = next;
                }
            }
            foreach (var route in m_DropRoutes)
            {
                var foot = bodyPosition - Vector3.up * DogBody.StandHeight;
                if (Vector3.Distance(foot, route.start) > 0.45f) continue;
                for (var i = Mathf.Max(0, next - 1); i + 1 < corners.Length; i++)
                {
                    if (Vector3.Distance(corners[i], route.start) > 0.2f ||
                        Vector3.Distance(corners[i + 1], route.end) > 0.2f) continue;
                    traversal.active = true;
                    traversal.elapsed = 0f;
                    traversal.destination = route.end;
                    var outward = Vector3.right * Mathf.Sign(route.end.x - m_Arena.Center.x);
                    traversal.hasExit = TryGroundExit(route.end, outward, out traversal.exit);
                    var canContinueOutward = traversal.hasExit &&
                        Vector3.Dot(traversal.exit - route.end, outward) > 0.5f &&
                        ClearVolume(route.end, traversal.exit, route.end.y, route.start.y + BodyHeight);
                    traversal.flightAim = canContinueOutward ? traversal.exit : route.end;
                    if (progress != null) progress.next = i + 2;
                    desired = traversal.flightAim - bodyPosition;
                    desired.y = 0f;
                    return true;
                }
            }
            for (var i = next; i < corners.Length; i++)
            {
                desired = corners[i] - bodyPosition;
                desired.y = 0f;
                if (progress != null)
                {
                    var segment = corners[i] - corners[i - 1];
                    segment.y = 0f;
                    var passed = Vector3.Dot(-desired, segment) > 0f;
                    if (passed && i + 1 < corners.Length && !IsDropSegment(corners[i], corners[i + 1]) &&
                        CanWalkStraightTo(bodyPosition, corners[i + 1]))
                    {
                        progress.next = i + 1;
                        continue;
                    }
                    progress.next = desired.magnitude <= 0.35f ? i + 1 : i;
                }
                if (desired.magnitude > 0.35f)
                {
                    desired = LookAhead(bodyPosition, corners, i, desired);
                    return true;
                }
            }
            desired = target - bodyPosition;
            desired.y = 0f;
            return true;
        }

        bool CanWalkStraightTo(Vector3 bodyPosition, Vector3 surfaceTarget)
        {
            var foot = bodyPosition - Vector3.up * DogBody.StandHeight;
            return NavMesh.SamplePosition(foot, out var start, 0.9f, m_Filter) &&
                !NavMesh.Raycast(start.position, surfaceTarget, out _, m_Filter);
        }

        Vector3 LookAhead(Vector3 bodyPosition, Vector3[] corners, int next, Vector3 direct)
        {
            var foot = bodyPosition - Vector3.up * DogBody.StandHeight;
            if (!NavMesh.SamplePosition(foot, out var start, 0.9f, m_Filter)) return direct;
            var from = start.position;
            var remaining = 1.5f;
            var aim = corners[next];
            for (var i = next; i < corners.Length; i++)
            {
                // A drop must still enter its explicit traversal state, never be shortcut.
                if (i > next && IsDropSegment(corners[i - 1], corners[i])) break;
                var length = Vector3.Distance(from, corners[i]);
                var candidate = Vector3.MoveTowards(from, corners[i], remaining);
                if (NavMesh.Raycast(start.position, candidate, out _, m_Filter)) break;
                aim = candidate;
                if (length >= remaining) break;
                remaining -= length;
                from = corners[i];
            }
            var desired = aim - bodyPosition;
            desired.y = 0f;
            // Preserve distance information used by sprint decisions on long straight segments.
            return desired.sqrMagnitude > 0.001f ?
                desired.normalized * Mathf.Max(direct.magnitude, desired.magnitude) : direct;
        }

        bool IsDropSegment(Vector3 start, Vector3 end)
        {
            foreach (var route in m_DropRoutes)
                if (Vector3.Distance(start, route.start) < 0.2f && Vector3.Distance(end, route.end) < 0.2f)
                    return true;
            return false;
        }

        public bool EscapeTarget(Vector3 me, Vector3 threat, Vector3 heading, Vector3? currentTarget,
            out Vector3 target)
        {
            if (m_Candidate == null) m_Candidate = new NavMeshPath();
            target = me;
            var best = float.NegativeInfinity;
            // Keep a valid goal unless another route improves its score by a meaningful margin.
            if (currentTarget.HasValue)
                ScoreEscape(currentTarget.Value, me, threat, heading, ref best, ref target, 1f, 0.9f);
            var half = m_Arena.Rules.arenaSize * 0.5f - 1.5f;
            for (var x = -2; x <= 2; x++)
            {
                for (var z = -2; z <= 2; z++)
                {
                    var ground = m_Arena.Center + new Vector3(x * half * 0.5f, 0f, z * half * 0.5f);
                    ScoreEscape(ground + Vector3.up * DogBody.StandHeight, me, threat, heading, ref best, ref target);
                }
            }
            if (m_Arena.Rules.platformEnabled)
            {
                var deck = m_Arena.Center + Vector3.up *
                    (m_Arena.Terrain.PlatformHeight + DogBody.StandHeight);
                ScoreEscape(deck, me, threat, heading, ref best, ref target);
            }
            return !float.IsNegativeInfinity(best);
        }

        void ScoreEscape(Vector3 candidate, Vector3 me, Vector3 threat, Vector3 heading,
            ref float best, ref Vector3 target, float minimumDistance = 2.5f, float retention = 0f)
        {
            if ((candidate - me).magnitude < minimumDistance || !FindPath(me, candidate, m_Candidate)) return;
            var corners = m_Candidate.corners;
            var length = 0f;
            var nearestThreat = Vector3.Distance(me, threat);
            for (var i = 1; i < corners.Length; i++)
            {
                var segment = Vector3.Distance(corners[i - 1], corners[i]);
                for (var sample = 0.5f; sample <= segment && length + sample <= 4f; sample += 0.5f)
                {
                    var point = Vector3.Lerp(corners[i - 1], corners[i], sample / segment) +
                        Vector3.up * DogBody.StandHeight;
                    nearestThreat = Mathf.Min(nearestThreat, Vector3.Distance(point, threat));
                }
                length += segment;
            }
            var distance = Vector3.Distance(candidate, threat);
            var next = corners.Length > 1 ? corners[1] + Vector3.up * DogBody.StandHeight : candidate;
            var approach = Mathf.Max(0f, Vector3.Distance(me, threat) - nearestThreat);
            var direction = next - me;
            direction.y = 0f;
            var turn = Vector3.Angle(heading, direction);
            var score = distance - 0.18f * length - 1.5f * approach - 0.006f * turn + retention;
            if (m_Arena.Terrain.IsMud(candidate)) score -= 2f;
            if (score <= best) return;
            best = score;
            target = corners[corners.Length - 1] + Vector3.up * DogBody.StandHeight;
        }

        void Clear()
        {
            foreach (var link in m_DropLinks) if (link.valid) link.Remove();
            m_DropLinks.Clear();
            m_DropRoutes.Clear();
            if (m_Instance.valid) m_Instance.Remove();
            if (m_Data == null) return;
            if (Application.isPlaying) Destroy(m_Data);
            else DestroyImmediate(m_Data);
            m_Data = null;
        }

        void OnDestroy() => Clear();
    }
}
