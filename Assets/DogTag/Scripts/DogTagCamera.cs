using UnityEngine;
using UnityEngine.InputSystem;

namespace DogTag
{
    /// <summary>Frames an arena from above, or follows one of its dogs. C cycles the view,
    /// N moves to the next arena.</summary>
    [RequireComponent(typeof(Camera))]
    public class DogTagCamera : MonoBehaviour
    {
        enum View
        {
            Overview,
            FollowFirst,
            FollowSecond
        }

        View m_View;
        bool m_Placed;

        void LateUpdate()
        {
            var env = DogTagEnvironment.Instance;
            if (env == null || env.Arenas.Count == 0)
            {
                return;
            }
            var keyboard = Keyboard.current;
            if (keyboard != null)
            {
                if (keyboard.cKey.wasPressedThisFrame)
                {
                    m_View = (View)(((int)m_View + 1) % 3);
                }
                if (keyboard.nKey.wasPressedThisFrame)
                {
                    env.ViewedArena = (env.ViewedArena + 1) % env.Arenas.Count;
                    m_Placed = false;
                }
            }

            var arena = env.Arenas[Mathf.Clamp(env.ViewedArena, 0, env.Arenas.Count - 1)];
            Vector3 target;
            Vector3 position;
            if (m_View == View.Overview)
            {
                var size = arena.Rules.arenaSize;
                target = arena.Center - new Vector3(0f, 0f, size * 0.06f);
                position = target + new Vector3(0f, size * 0.85f, -size * 0.8f);
            }
            else
            {
                var dog = arena.Dogs[m_View == View.FollowFirst ? 0 : 1].Body;
                target = dog.Torso.transform.position + Vector3.up * 0.3f;
                position = target - dog.HeadingForward * 4.5f + Vector3.up * 2.2f;
            }

            var blend = m_Placed ? 1f - Mathf.Exp(-4f * Time.unscaledDeltaTime) : 1f;
            transform.position = Vector3.Lerp(transform.position, position, blend);
            transform.rotation = Quaternion.Slerp(transform.rotation, Quaternion.LookRotation(target - transform.position), blend);
            m_Placed = true;
        }
    }
}
