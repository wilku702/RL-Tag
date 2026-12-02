using System.Collections.Generic;
using UnityEngine;

namespace DogTag
{
    /// <summary>Builds visuals out of Unity's primitive meshes and tinted copies of one base
    /// material, so the environment needs no imported art.</summary>
    public static class Shapes
    {
        static readonly Dictionary<PrimitiveType, Mesh> s_Meshes = new Dictionary<PrimitiveType, Mesh>();
        static readonly Dictionary<Color, Material> s_Materials = new Dictionary<Color, Material>();
        static Material s_Base;

        /// <summary>Material to tint. Use a material asset referenced from the scene: a player build
        /// only includes shaders that something in it references.</summary>
        public static void SetBaseMaterial(Material material)
        {
            if (material != null && material != s_Base)
            {
                s_Base = material;
                s_Materials.Clear();
            }
        }

        public static Mesh MeshOf(PrimitiveType type)
        {
            if (!s_Meshes.TryGetValue(type, out var mesh) || mesh == null)
            {
                var probe = GameObject.CreatePrimitive(type);
                mesh = probe.GetComponent<MeshFilter>().sharedMesh;
                if (s_Base == null)
                {
                    s_Base = probe.GetComponent<MeshRenderer>().sharedMaterial;
                }
                Object.DestroyImmediate(probe);
                s_Meshes[type] = mesh;
            }
            return mesh;
        }

        public static Material Mat(Color color, float smoothness = 0.15f)
        {
            if (s_Materials.TryGetValue(color, out var mat) && mat != null)
            {
                return mat;
            }
            if (s_Base == null)
            {
                MeshOf(PrimitiveType.Cube);
            }
            mat = new Material(s_Base) { name = "DogTag " + ColorUtility.ToHtmlStringRGB(color), color = color };
            mat.SetColor("_BaseColor", color);
            mat.SetFloat("_Smoothness", smoothness);
            mat.SetFloat("_Glossiness", smoothness);
            s_Materials[color] = mat;
            return mat;
        }

        /// <summary>A mesh-only part (no collider). Euler angles and scale are local.</summary>
        public static Transform Part(PrimitiveType type, Transform parent, string name, Vector3 position,
            Vector3 euler, Vector3 scale, Color color, bool castShadows = true)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = position;
            go.transform.localRotation = Quaternion.Euler(euler);
            go.transform.localScale = scale;
            go.AddComponent<MeshFilter>().sharedMesh = MeshOf(type);
            var renderer = go.AddComponent<MeshRenderer>();
            renderer.sharedMaterial = Mat(color);
            if (!castShadows)
            {
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            }
            return go.transform;
        }

        public static Transform Pivot(Transform parent, string name, Vector3 position, Vector3 euler = default)
        {
            var t = new GameObject(name).transform;
            t.SetParent(parent, false);
            t.localPosition = position;
            t.localRotation = Quaternion.Euler(euler);
            return t;
        }
    }
}
