using System.Collections.Generic;
using UnityEngine;
using UnityEngine.AI;

namespace DogTag
{
    /// <summary>Fixed, symmetric terrain. Dimensions shrink with small arenas to keep routes open.</summary>
    public class DogTagTerrain : MonoBehaviour
    {
        public float PlatformHeight => (m_AndrewLayout ? 1.1f : 1.2f) * m_Scale;
        public float PlatformWidth => (m_AndrewLayout ? 2.2f : 3.5f) * m_Scale;
        public float DeckLength => (m_AndrewLayout ? 1.1f : 3f) * m_Scale;
        public float RampLength => (m_AndrewLayout ? 2.6f : 3.5f) * m_Scale;
        public float PlatformHalfLength => DeckLength * 0.5f + RampLength;
        public Vector3 PlatformCenter => m_Platform.position;
        public Collider[] GroundSurfaces => m_Platform.GetComponentsInChildren<Collider>(true);

        float m_Scale;
        bool m_MudEnabled;
        bool m_PlatformEnabled;
        bool m_AndrewLayout;
        Transform m_Mud;
        Transform m_Platform;
        static Mesh s_RampMesh;

        public void Configure(float size, bool mud, bool platform, bool andrewLayout = false, bool centerPlatform = false)
        {
            m_Scale = Mathf.Min(1f, size / 20f);
            m_AndrewLayout = andrewLayout;
            if (m_Mud == null)
            {
                Build();
            }
            m_MudEnabled = mud;
            m_PlatformEnabled = platform;
            m_Mud.gameObject.SetActive(mud);
            m_Platform.gameObject.SetActive(platform);
            m_Platform.localPosition = new Vector3(andrewLayout && !centerPlatform ? -size * 0.375f : 0f, 0f, 0f);
            m_Platform.localScale = new Vector3(PlatformWidth / 3.5f, PlatformHeight / 1.2f,
                PlatformHalfLength / 5f);
            // The short Andrew deck and ramps share the same solid wedge mesh, but need
            // independent longitudinal scales to retain their original dimensions.
            var deck = m_Platform.Find("Solid Deck");
            var deckRatio = DeckLength / (3f * m_Platform.localScale.z);
            deck.localScale = new Vector3(3.5f, 1.2f, 3f * deckRatio);
            foreach (Transform child in m_Platform)
            {
                if (child.name.StartsWith("Ramp"))
                {
                    var rampRatio = RampLength / (3.5f * m_Platform.localScale.z);
                    child.localScale = new Vector3(1f, 1f, rampRatio);
                    var side = child.name == "Ramp0" ? 1f : -1f;
                    child.localPosition = new Vector3(0f, 0f, side * (DeckLength * 0.5f /
                        m_Platform.localScale.z - 1.5f * rampRatio));
                }
                else if (child.name == "Deck Edge")
                    child.localScale = new Vector3(0.1f, 0.01f, 3f * deckRatio);
            }
            for (var i = 0; i < m_Mud.childCount; i++)
            {
                var patch = m_Mud.GetChild(i);
                patch.gameObject.SetActive(andrewLayout || i < 2);
                patch.localPosition = andrewLayout
                    ? new Vector3((i % 2 == 0 ? -1f : 1f) * size * 0.24f, 0.006f,
                        (i == 0 || i == 3 ? -1f : 1f) * size * 0.19f)
                    : new Vector3((i == 0 ? -1f : 1f) * size * 0.29f, 0.006f, 0f);
                patch.localScale = andrewLayout ? new Vector3(size * 0.2f, 0.01f, size * 0.2f) :
                    new Vector3(size * 0.18f, 0.01f, size * 0.24f);
            }
        }

        void Build()
        {
            m_Mud = Shapes.Pivot(transform, "Mud", Vector3.zero);
            var brown = new Color(0.28f, 0.18f, 0.12f);
            for (var i = 0; i < 4; i++)
            {
                Shapes.Part(PrimitiveType.Cylinder, m_Mud, "MudPatch" + i, Vector3.zero,
                    Vector3.zero, Vector3.one, brown, false);
            }
            m_Platform = Shapes.Pivot(transform, "Double Ramp Platform", Vector3.zero);
            var stone = new Color(0.49f, 0.55f, 0.57f);
            var deck = Shapes.Part(PrimitiveType.Cube, m_Platform, "Solid Deck",
                new Vector3(0f, 0.6f, 0f), Vector3.zero, new Vector3(3.5f, 1.2f, 3f), stone);
            deck.gameObject.AddComponent<BoxCollider>();

            // A solid wedge joins the ground at z=5 to the deck at z=1.5.
            if (s_RampMesh == null)
            {
                s_RampMesh = new Mesh { name = "DogTag Ramp Wedge" };
                s_RampMesh.vertices = new[]
                {
                    new Vector3(-1.75f, 0f, 1.5f), new Vector3(1.75f, 0f, 1.5f),
                    new Vector3(-1.75f, 1.2f, 1.5f), new Vector3(1.75f, 1.2f, 1.5f),
                    new Vector3(-1.75f, 0f, 5f), new Vector3(1.75f, 0f, 5f)
                };
                s_RampMesh.triangles = new[]
                {
                    2, 4, 3, 3, 4, 5,
                    0, 1, 4, 1, 5, 4,
                    0, 2, 1, 1, 2, 3,
                    0, 4, 2, 1, 3, 5
                };
                s_RampMesh.RecalculateNormals();
                s_RampMesh.RecalculateBounds();
            }
            for (var i = 0; i < 2; i++)
            {
                var ramp = Shapes.Pivot(m_Platform, "Ramp" + i, Vector3.zero,
                    new Vector3(0f, i * 180f, 0f));
                ramp.gameObject.AddComponent<MeshFilter>().sharedMesh = s_RampMesh;
                ramp.gameObject.AddComponent<MeshRenderer>().sharedMaterial = Shapes.Mat(stone);
                var collider = ramp.gameObject.AddComponent<MeshCollider>();
                collider.sharedMesh = s_RampMesh;
                collider.convex = true;
            }
            var trim = new Color(0.95f, 0.77f, 0.22f);
            for (var side = -1; side <= 1; side += 2)
            {
                Shapes.Part(PrimitiveType.Cube, m_Platform, "Deck Edge", new Vector3(side * 1.68f, 1.205f, 0f),
                    Vector3.zero, new Vector3(0.1f, 0.01f, 3f), trim, false);
            }
        }

        public bool IsMud(Vector3 worldPosition)
        {
            if (!m_MudEnabled)
            {
                return false;
            }
            var p = transform.InverseTransformPoint(worldPosition);
            // Elevated dogs do not touch ground-level mud.
            if (p.y > DogBody.StandHeight + 0.2f || p.y < -0.2f)
            {
                return false;
            }
            foreach (Transform patch in m_Mud)
            {
                if (!patch.gameObject.activeSelf) continue;
                var x = (p.x - patch.localPosition.x) / (patch.localScale.x * 0.5f);
                var z = (p.z - patch.localPosition.z) / (patch.localScale.z * 0.5f);
                if (x * x + z * z <= 1f)
                {
                    return true;
                }
            }
            return false;
        }

        public bool BlocksPlacement(Vector3 localPosition, float clearance)
        {
            if (m_PlatformEnabled && Mathf.Abs(localPosition.x - m_Platform.localPosition.x) < PlatformWidth * 0.5f + clearance &&
                Mathf.Abs(localPosition.z) < PlatformHalfLength + clearance)
            {
                return true;
            }
            if (m_MudEnabled)
            {
                foreach (Transform patch in m_Mud)
                {
                    if (!patch.gameObject.activeSelf) continue;
                    var x = (localPosition.x - patch.localPosition.x) / (patch.localScale.x * 0.5f + clearance);
                    var z = (localPosition.z - patch.localPosition.z) / (patch.localScale.z * 0.5f + clearance);
                    if (x * x + z * z <= 1f)
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        /// <summary>Ground-plane map probe, in world metres. Ignores elevation and occlusion.
        /// Returns maxDistance if there is no mud ahead within range, zero if already inside.</summary>
        public float DistanceToMud(Vector3 worldOrigin, Vector3 worldDirection, float maxDistance)
        {
            maxDistance = Mathf.Max(0f, maxDistance);
            worldDirection.y = 0f;
            if (!m_MudEnabled || worldDirection.sqrMagnitude < 1e-6f || maxDistance == 0f) return maxDistance;
            var origin = transform.InverseTransformPoint(worldOrigin);
            var direction = transform.InverseTransformVector(worldDirection.normalized);
            var nearest = maxDistance;
            foreach (Transform patch in m_Mud)
            {
                if (!patch.gameObject.activeSelf) continue;
                var radiusX = patch.localScale.x * 0.5f;
                var radiusZ = patch.localScale.z * 0.5f;
                var dx = direction.x / radiusX;
                var dz = direction.z / radiusZ;
                var a = dx * dx + dz * dz;
                if (a < 1e-8f) continue;
                var x = (origin.x - patch.localPosition.x) / radiusX;
                var z = (origin.z - patch.localPosition.z) / radiusZ;
                var c = x * x + z * z - 1f;
                if (c <= 0f) return 0f;
                // Intersect the heading ray with the same ellipses used by IsMud.
                var b = 2f * (x * dx + z * dz);
                var discriminant = b * b - 4f * a * c;
                if (discriminant < 0f) continue;
                var distance = (-b - Mathf.Sqrt(discriminant)) / (2f * a);
                if (distance >= 0f) nearest = Mathf.Min(nearest, distance);
            }
            return nearest;
        }

        public void AddMudNavigationAreas(List<NavMeshBuildSource> sources, int area)
        {
            if (!m_MudEnabled) return;
            // Rectangular bounds conservatively approximate the visible elliptical patches.
            foreach (Transform patch in m_Mud)
            {
                if (!patch.gameObject.activeSelf) continue;
                sources.Add(new NavMeshBuildSource
                {
                    shape = NavMeshBuildSourceShape.ModifierBox,
                    transform = Matrix4x4.TRS(patch.position + Vector3.up * 0.2f, Quaternion.identity, Vector3.one),
                    size = new Vector3(patch.lossyScale.x, 1f, patch.lossyScale.z),
                    area = area
                });
            }
        }

    }
}
