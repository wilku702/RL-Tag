using System;
using System.Collections.Generic;
using UnityEngine;

namespace DogTag
{
    /// <summary>Tracks whether a body part touches the arena floor.</summary>
    public class GroundContact : MonoBehaviour
    {
        public Collider[] Surfaces;
        public Collider Floor;
        readonly HashSet<Collider> m_Contacts = new HashSet<Collider>();
        public bool Touching => m_Contacts.Count > 0;

        public void Clear() => m_Contacts.Clear();

        void OnCollisionEnter(Collision collision) => OnCollisionStay(collision);

        void OnCollisionStay(Collision collision)
        {
            if (collision.collider == Floor ||
                (Surfaces != null && Array.IndexOf(Surfaces, collision.collider) >= 0))
            {
                m_Contacts.Add(collision.collider);
            }
        }

        void OnCollisionExit(Collision collision)
        {
            m_Contacts.Remove(collision.collider);
        }
    }
}
