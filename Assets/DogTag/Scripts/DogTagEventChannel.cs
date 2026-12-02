using System;
using Unity.MLAgents.SideChannels;

namespace DogTag
{
    /// <summary>
    /// Tells Python what happened in the game, so it can fill gymnasium's <c>info</c> dict.
    /// Each message is: int32 event, int32 arena, int32 dog (the tagger or the dog that fell;
    /// -1 when no dog applies), float32 seconds since the episode started.
    /// Mirrored by <c>python/dogtag/channels.py</c>.
    /// </summary>
    public class DogTagEventChannel : SideChannel
    {
        public const string Id = "3f1a9b52-7c4e-4d8a-9e61-0b2d5c7a8e14";

        public enum Event
        {
            Tag = 0,
            Fall = 1,
            Timeout = 2,
            OutOfBounds = 3
        }

        public DogTagEventChannel()
        {
            ChannelId = new Guid(Id);
        }

        protected override void OnMessageReceived(IncomingMessage msg)
        {
        }

        public void Send(Event type, int arena, int dog, float seconds)
        {
            using (var msg = new OutgoingMessage())
            {
                msg.WriteInt32((int)type);
                msg.WriteInt32(arena);
                msg.WriteInt32(dog);
                msg.WriteFloat32(seconds);
                QueueMessageToSend(msg);
            }
        }
    }
}
