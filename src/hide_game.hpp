#pragma once
// MGPU Bridge - PK23 (HideGame, QueueFirst): less in the way of a frame on the neural card
//
// HideGame. The neural picture lies over the game's window, and the monitors hang on the neural card. So nobody sees the game's own picture - but Windows still
// takes it there. Over the runs of 2026-12-31 and 2027-01-01 the neural card's link carried about 69 MB for every picture the game presented, on top of what the
// bridge copies (21 MB, packed), whether the bridge showed one or two pictures for it. That is time on a Gen4 x4 link, and time of the card.
// A swap chain can say which part of its buffers is to be shown (IDXGISwapChain2::SetSourceSize). As long as the neural picture is on screen it says: a corner of
// 1/32 by 1/32. The game draws as ever, its buffers stay what they are, and what the bridge reads from them too. Whenever the neural picture is taken off the
// screen, the next Present of the game shows all of it again.
//
// QueueFirst. The frame's lists run on a queue of D3D12_COMMAND_QUEUE_PRIORITY_HIGH instead of a normal one.
//
// 0 off (also when the key is absent), 1 try it out and keep it if it helps (hide_trial.hpp), 2 on without asking. Trying needs CardTimes=1.

struct ID3D12CommandQueue;
namespace mgpu::hidegame
{
void arm(int hide, int first, bool second_queue, bool timed);    // bridge thread, where the stream arms
void frame(double ms, double wait, bool generated);              // bridge thread: a frame is through
bool first();                                                    // bridge thread: the next frame's lists go to the queue of high priority
void disarm();                                                   // the stream ends
void present(void *game_chain);                                  // the game's thread, before its Present
void chain_changed();                                            // the game's chain was made, or its buffers were made anew
}
