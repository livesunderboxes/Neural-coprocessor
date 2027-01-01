#pragma once
// PK22: which size did the game render at?
//
// The depth tap makes its picture at that size (R312, DepthTransport=3), and depth and motion can only be packed when both have the same one (PK5, PackLanes). The
// answer was read from Width/Height in the game's DLSS table. A game may use that table for its question to NGX too ("which render size suits this output?"), and
// then Width/Height is the size of the screen, OutWidth/OutHeight the advice. The GTA VI build cnf-ee424ca0e9 does (2027-01-01): it renders at 3408x1440, and the
// tap got 3413x1440 in one run, the advice, and 5120x2160 in the next, the screen. Both times packing went off, and a frame's copy took 9.4 and 10 to 15 ms, not 4.5.
//
// What a game renders into it has to say at every DLSS call: the subrect. If its vectors are at render resolution (MVLowRes) and their texture is as large as that
// subrect, that is the size, whatever Width/Height says. With a larger texture (dynamic resolution) the subrect may be smaller than what the game renders into at
// other times; there Width/Height is taken as before. The swapped table of R327 stays as it was.
namespace mgpu::rsize
{
struct size { unsigned w = 0u, h = 0u; bool operator==(const size &o) const { return w == o.w && h == o.h; } bool set() const { return w != 0u && h != 0u; } };
struct facts { size render, display, sub, vectors; bool called = false, low_res = false; };     // called: a DLSS call has been seen, so sub and vectors are this game's own
enum why { WAIT, TABLE, SUBRECT, SWAPPED, VECTORS };
static const unsigned PATIENCE = 200u;                                     // frames to wait for the first call's own numbers; the stream arms 240 after it

inline why choose(const facts &f, unsigned waited, size &out)
{
    if (f.called && f.low_res && f.sub.set() && f.vectors == f.sub) { out = f.sub; return f.render == f.sub ? TABLE : VECTORS; }
    if (!f.called && waited < PATIENCE) return WAIT;
    if (!f.render.set()) { if (!f.sub.set()) return WAIT; out = f.sub; return SUBRECT; }
    if (f.display.set() && f.render.w > f.display.w && f.render.h > f.display.h && f.sub.set() && f.sub.w <= f.display.w && f.sub.h <= f.display.h) { out = f.sub; return SWAPPED; }
    out = f.render; return TABLE;
}
}
