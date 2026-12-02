using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace DogTag.EditorTools
{
    /// <summary>
    /// DogTag menu: recreate the scene and build standalone players for Python to launch.
    /// From a terminal (with the project closed in Unity):
    /// <code>
    /// Unity -batchmode -nographics -projectPath . -executeMethod DogTag.EditorTools.DogTagMenu.BuildMacOS -logFile build.log
    /// </code>
    /// </summary>
    public static class DogTagMenu
    {
        public const string ScenePath = "Assets/DogTag/Scenes/DogTag.unity";
        public const string MaterialPath = "Assets/DogTag/Materials/DogTagBase.mat";

        [MenuItem("DogTag/Create Scene")]
        static void CreateSceneMenu()
        {
            if (File.Exists(ScenePath) &&
                !EditorUtility.DisplayDialog("Dog Tag", $"Replace {ScenePath}?", "Replace", "Cancel"))
            {
                return;
            }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
            {
                return;
            }
            CreateScene();
        }

        public static void CreateScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            foreach (var root in scene.GetRootGameObjects())
            {
                if (root.TryGetComponent<Camera>(out var camera))
                {
                    root.AddComponent<DogTagCamera>();
                    camera.fieldOfView = 50f;
                    camera.transform.position = new Vector3(0f, 17f, -17f);
                    camera.transform.LookAt(Vector3.zero);
                }
                if (root.TryGetComponent<Light>(out var light))
                {
                    light.transform.rotation = Quaternion.Euler(55f, -35f, 0f);
                    light.intensity = 1.3f;
                    light.shadows = LightShadows.Soft;
                }
            }
            var environment = new GameObject("DogTag Environment").AddComponent<DogTagEnvironment>();
            environment.baseMaterial = BaseMaterial();
            RebuildPreview(environment);
            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
            EditorSceneManager.SaveScene(scene, ScenePath);
            Debug.Log($"Created {ScenePath}");
        }

        [MenuItem("DogTag/Rebuild Preview")]
        static void RebuildPreviewMenu()
        {
            var environment = Object.FindFirstObjectByType<DogTagEnvironment>();
            if (environment == null)
            {
                EditorUtility.DisplayDialog("Dog Tag", "Open a scene with a DogTag Environment first " +
                    "(DogTag > Create Scene).", "OK");
                return;
            }
            RebuildPreview(environment);
            EditorSceneManager.MarkSceneDirty(environment.gameObject.scene);
        }

        /// <summary>
        /// The arenas and dogs are built from code when Play starts. So the scene is not empty in edit
        /// mode, this adds a static picture of the first arena under the environment, built from the
        /// inspector settings. It is tagged EditorOnly (left out of builds) and removed on Play.
        /// </summary>
        public static void RebuildPreview(DogTagEnvironment environment)
        {
            var old = environment.transform.Find(DogTagEnvironment.PreviewName);
            if (old != null)
            {
                Object.DestroyImmediate(old.gameObject);
            }
            Shapes.SetBaseMaterial(environment.baseMaterial);
            var root = new GameObject(DogTagEnvironment.PreviewName) { tag = "EditorOnly" };
            root.transform.SetParent(environment.transform, false);
            var arena = root.AddComponent<TagArena>();
            arena.BuildPreview(environment);

            // Keep only what is drawn.
            Object.DestroyImmediate(arena);
            foreach (var joint in root.GetComponentsInChildren<Joint>(true))
            {
                Object.DestroyImmediate(joint);
            }
            foreach (var component in root.GetComponentsInChildren<MonoBehaviour>(true))
            {
                Object.DestroyImmediate(component);
            }
            foreach (var collider in root.GetComponentsInChildren<Collider>(true))
            {
                Object.DestroyImmediate(collider);
            }
            foreach (var body in root.GetComponentsInChildren<Rigidbody>(true))
            {
                Object.DestroyImmediate(body);
            }
            foreach (Transform child in root.transform.Cast<Transform>().ToArray())
            {
                if (!child.gameObject.activeSelf)
                {
                    Object.DestroyImmediate(child.gameObject);
                }
            }
        }

        /// <summary>The material everything is tinted from: a copy of the render pipeline's default
        /// material, saved as an asset so builds include its shader.</summary>
        static Material BaseMaterial()
        {
            var material = AssetDatabase.LoadAssetAtPath<Material>(MaterialPath);
            if (material != null)
            {
                return material;
            }
            // URP projects may set the pipeline per quality level only, so ask for the current one.
            var pipeline = GraphicsSettings.currentRenderPipeline;
            if (pipeline != null && pipeline.defaultMaterial != null)
            {
                material = new Material(pipeline.defaultMaterial);
            }
            else
            {
                material = new Material(Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard"));
            }
            material.name = "DogTagBase";
            Directory.CreateDirectory(Path.GetDirectoryName(MaterialPath));
            AssetDatabase.CreateAsset(material, MaterialPath);
            return material;
        }

        [MenuItem("DogTag/Build macOS Player")]
        public static void BuildMacOS() => Build(BuildTarget.StandaloneOSX, "Builds/DogTag.app");

        [MenuItem("DogTag/Build Windows Player")]
        public static void BuildWindows() => Build(BuildTarget.StandaloneWindows64, "Builds/Windows/DogTag.exe");

        [MenuItem("DogTag/Build Linux Player")]
        public static void BuildLinux() => Build(BuildTarget.StandaloneLinux64, "Builds/Linux/DogTag.x86_64");

        static void Build(BuildTarget target, string path)
        {
            if (!File.Exists(ScenePath))
            {
                CreateScene();
            }
            // ML-Agents players must keep simulating while their window is unfocused or hidden.
            PlayerSettings.runInBackground = true;
            PlayerSettings.visibleInBackground = true;
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 1280;
            PlayerSettings.defaultScreenHeight = 720;
            PlayerSettings.resizableWindow = true;

            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = path,
                target = target,
                targetGroup = BuildTargetGroup.Standalone,
                options = BuildOptions.None
            });
            var succeeded = report.summary.result == BuildResult.Succeeded;
            if (succeeded)
            {
                Debug.Log($"Built {path}");
            }
            else
            {
                Debug.LogError($"Building {path} failed: {report.summary.result}");
            }
            if (Application.isBatchMode)
            {
                EditorApplication.Exit(succeeded ? 0 : 1);
            }
        }
    }
}
