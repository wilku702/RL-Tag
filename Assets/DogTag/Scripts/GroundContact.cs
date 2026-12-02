using UnityEngine;

namespace DogTag
{
    /// <summary>Tracks whether a body part touches the arena floor.</summary>
    public class GroundContact : MonoBehaviour
    {
        public Collider Floor;
        public bool Touching;

        void OnCollisionEnter(Collision collision)
        {
            if (collision.collider == Floor)
            {
                Touching = true;
            }
        }

        void OnCollisionStay(Collision collision)
        {
            if (collision.collider == Floor)
            {
                Touching = true;
            }
        }

        void OnCollisionExit(Collision collision)
        {
            if (collision.collider == Floor)
            {
                Touching = false;
            }
        }
    }
}
