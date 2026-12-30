// PK3: auto_cap.hpp against a simulated game and neural card. Not part of the add-on build.
//   g++ -std=c++17 -O2 -I src tests/auto_cap_test.cpp -o auto_cap_test && ./auto_cap_test
// Per scene: no useful cap, a fixed cap, FrameCapAuto. "delay" runs from the moment the game starts a frame until the
// neural card has finished it, game's own work included.
#include "auto_cap.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
using mgpu::autocap::controller;

struct scene { const char *name; std::function<double(double)> cpu, gpu, nr; double copy, link, noise; std::function<bool(double)> neural_on; std::function<double(double)> turn = [](double) { return 0.8; }; };   // turn: how long the bridge needs to pick up a frame that is waiting
struct result { double game, neural, missed, delay, p95, gap_sd, idle; };

// The neural card as gpu1_context runs it: one copy queue, one evaluate at a time. A copy started before its frame's turn
// (LateLatch) runs beside the evaluate before it. The bridge looks for a newer frame once, `list - copy - 1.5` ms after it
// has submitted a frame; with ARRIVAL (LateLatchArrival=1) it then also waits for one to arrive.
static bool ARRIVAL = true;
static result run(const scene &sc, int mode, double cap, double seconds, unsigned seed = 7)
{
    std::mt19937 rng(seed); std::normal_distribution<double> nd(0.0, 1.0);
    const double DT = 0.05, END = seconds * 1000.0;
    controller c;
    struct fr { double start = 0, sig = 0, gpu = 0, arr = 1e18; };
    std::vector<fr> F(1);
    unsigned long long made = 0, rendered = 0, arrived = 0, taken = 0, evaluated = 0, passed = 0;
    int gs = 0; double g_until = 0; unsigned long long f = 0;                 // game thread: 0 may start, 1 recording, 2 present blocked, 3 held
    double gpu_free = 0, next_cap = 0, hold_to = 0;
    bool nbusy = false, looked = false; double n_end = 0, latch_at = 0, nr_est = 25, cq_free = 0; unsigned long long nf = 0, latched = 0;
    std::vector<double> delays, ends; double idle = 0;
    auto jit = [&](double v, double rel) { const double k = 1.0 + rel * nd(rng); return v * (k < 0.6 ? 0.6 : k > 1.8 ? 1.8 : k); };
    for (double t = 0; t < END; t += DT)
    {
        // the game's thread
        if (gs == 3 && t >= hold_to) gs = 0;
        if (gs == 4 && (f < 2 || F[f - 1].arr <= t || t >= hold_to)) { gs = 5; }
        if (gs == 5) { const double d = c.due(f, t); hold_to = d; gs = 3; if (t >= d) gs = 0; }
        if (gs == 0) { ++f; F.push_back(fr{}); F[f].start = t; c.released(f, t); g_until = t + jit(sc.cpu(t), sc.noise); gs = 1; }
        if (gs == 1 && t >= g_until) gs = 2;
        if (gs == 2 && (f < 3 || F[f - 2].gpu <= t))                          // the swap chain lets it run two frames ahead
        {
            const double st = std::max(F[f].start + (t - F[f].start) * 0.4, gpu_free);   // the card starts on it while it is being recorded
            gpu_free = std::max(st + jit(sc.gpu(t), sc.noise), t); F[f].gpu = gpu_free; F[f].arr = gpu_free + sc.link; F[f].sig = t; made = f; ++rendered;
            if (mode == 1) { next_cap = std::max(next_cap, t - 1000.0 / cap) + 1000.0 / cap; hold_to = next_cap; gs = 3; }
            else if (mode == 2) { hold_to = t + 60.0; gs = 4; }
            else gs = 0;
        }
        while (arrived < made && F[arrived + 1].arr <= t) { ++arrived; c.arrived(arrived, t); }
        // the neural card: newest frame wins; a frame that is in by the latch point is copied while the last one is still worked on
        if (nbusy && latched == 0 && t >= latch_at && (!looked || ARRIVAL) && arrived > nf) { latched = arrived; cq_free = std::max(cq_free, t) + sc.copy; }
        if (nbusy && t >= latch_at) looked = true;
        if (nbusy && t >= n_end)
        {
            nbusy = false; c.ended(nf, t); if (t > 2000.0) { delays.push_back(t - F[nf].start); ends.push_back(t); } ++evaluated;
        }
        if (!nbusy && sc.neural_on(t))
        {
            unsigned long long p = 0; bool copied = false;
            if (latched > taken && arrived - latched <= 1) { p = latched; copied = true; }
            else if (arrived > taken) p = arrived;
            latched = 0;
            if (p)
            {
                if (taken && t > 2000.0) passed += p - taken - 1;
                const double sub = t + sc.turn(t), w = jit(sc.nr(t), sc.noise * 0.6);
                if (!copied) cq_free = std::max(cq_free, sub) + sc.copy;
                const double wait = std::max(0.0, cq_free - sub);
                taken = nf = p; nbusy = true; looked = false; n_end = sub + wait + w;
                latch_at = sub + std::max(0.0, nr_est - sc.copy - 1.5 + (ARRIVAL && wait > 0.0 ? sc.copy : 0.0)); nr_est = w;
                c.began(p, sub, sc.copy);
            }
            else if (t > 2000.0) idle += DT;
        }
    }
    result r{}; const double span = (END - 2000.0) / 1000.0; double m = 0; for (double d : delays) m += d; r.delay = delays.empty() ? 0 : m / (double)delays.size();
    std::vector<double> s = delays; std::sort(s.begin(), s.end()); r.p95 = s.empty() ? 0 : s[s.size() * 95 / 100];
    double gm = 0, gv = 0; for (size_t i = 1; i < ends.size(); ++i) gm += ends[i] - ends[i - 1]; gm /= std::max<size_t>(1, ends.size() - 1); for (size_t i = 1; i < ends.size(); ++i) gv += (ends[i] - ends[i - 1] - gm) * (ends[i] - ends[i - 1] - gm);
    r.gap_sd = std::sqrt(gv / std::max<size_t>(1, ends.size() - 1)); r.game = (double)rendered / seconds; r.neural = (double)delays.size() / span; r.missed = 100.0 * (double)passed / std::max(1.0, (double)(passed + delays.size())); r.idle = 100.0 * idle / (END - 2000.0); return r;
}

static int bad = 0;
static void check(bool ok, const char *what) { if (!ok) { ++bad; printf("   FAIL: %s\n", what); } }

// PK9. The game as it really is (Tequila's own log of 2026-12-29): one thread steps the world from the input, one records, one shows.
// "input" is the moment the step may start. mode 0: held in Present, 1: held at the step (FrameCapTick), 2: no cap.
struct chain { double tick, rec, gpu, nr, copy, link, turn, noise, wave; unsigned drop = 0; double blind_from = 1e18, blind_to = 1e18; double swing = 0.0, spike = 0.0; bool overlap = false; };   // overlap: the game's card begins while the frame is still being recorded, as measured on 2026-12-30. drop: every so many steps one is never shown; blind: presents without a number
struct outcome { double fps, card, total, missed, idle5090, idle5070, hold, sd, step_sd, turns, off, late = 0.0; };   // step_sd, turns: from step to step, and how the one goes with the next (-1: in turn). off: the world's step against the picture's
static mgpu::tiny::ai *TINY = nullptr;   // the one the last run used
static outcome run_chain(const chain &s,int mode,double secs,unsigned seed){
  std::mt19937 rng(seed); std::normal_distribution<double> nd; auto jit=[&](double v,double r){double k=1+r*nd(rng); return v*std::clamp(k,.6,1.8);};
  const double DT=.05, END=secs*1000; controller c; mgpu::autocap::tick_gate g; static mgpu::tiny::ai own; if(mode==3){ own=mgpu::tiny::ai{}; own.on=true; own.reset(); g.own=&own; TINY=&own; } g.even=mode>=2; if(mode>=2) mode=1;
  double ar1=0,ar2=0; const double keep=.8, fresh=std::sqrt(1-keep*keep); auto drift=[&](double &a){ a=keep*a+fresh*nd(rng); return std::clamp(1+s.swing*a,.6,1.8); }; long late=0,came=0;   // swing: what one frame needed says something about the next; spike: every 90 or so frames a step takes that much longer, and the next one a third of it
  double left=0; auto jump=[&]{ if(s.spike<=0) return 0.; if(left>0){const double l=left; left=0; return l;} if(rng()%90==0){left=s.spike/3; return s.spike;} return 0.; };
  struct fr{double tick=0,arr=1e18,gpu=0,sig=0;}; std::vector<fr>F(1);
  int ts=0; double t_until=0,ahead=0; unsigned long long K=0; std::vector<double> T(1,0); // the thread that steps
  int rs=0,ps=0; double r_until=0,hold_to=0,rel_t=0; unsigned long long rK=0; unsigned long long f=0,f_tick=0; double gpu_free=0,gidle=0,gpu_from=0; unsigned long long arrived=0,taken=0,nf=0,latched=0,passed=0;
  bool nb=false; double n_end=0,latch_at=0,est=25,cq=0,nidle=0,holdsum=0; std::vector<double> d1,d2,ends,began; long frames=0;
  for(double t=0;t<END;t+=DT){ double w=1+s.wave*std::sin(t/2300.)+.5*s.wave*std::sin(t/710.);
    // the thread that steps: 0 may begin, 1 held, 2 working, 3 waits for the one that records
    if(ts==0){ ++K; T.push_back(t); ts=1; }
    if(ts==1){ const bool mine=mode==1&&g.ready(t); static bool bound=false; if(g.own&&t<=T[K]) { bound=false; ahead=mine?g.due(c,t,true)-g.due(c,t,false,&bound):0; } const double due=mine?g.due(c,t):t; if(t>=due){ g.released(K,t,&c,t-T[K],ahead,bound); holdsum+=t-T[K]; T[K]=t; ts=2; t_until=t+jit(s.tick,s.noise)*drift(ar1)+jump();} }
    if(ts==2&&t>=t_until) ts=3;
    // the thread that records: 0 idle, 1 recording, 2 waits for the thread that shows
    if(rs==0&&ts==3&&s.drop&&K%s.drop==0) ts=0; else if(rs==0&&ts==3){ rs=1; gpu_from=s.overlap?std::max(t+1.5,gpu_free):0; r_until=t+jit(s.rec,s.noise); rK=K; ts=0; }
    if(rs==1&&t>=r_until) rs=2;
    // the thread that shows: 0 idle, 2 in Present (chain), 3 held by rule 2, 4 held until
    if(ps==4&&t>=hold_to) ps=0;
    if(ps==3&&(f<2||F[f-1].arr<=t||t>=hold_to)){ double d=c.due(f,t); if(d>t){holdsum+=d-t;} hold_to=d; ps=4; if(t>=d) ps=0; rel_t=std::max(d,t); }
    if(ps==0&&rs==2){ ++f; F.push_back({}); F[f].tick=T[rK]; f_tick=rK; c.released(f,rel_t>0?rel_t:t); rs=0; ps=2; double st=s.overlap?std::max(gpu_from,gpu_free):std::max(t+.3,gpu_free); if(gpu_free>0&&t>2000) gidle+=std::max(0.,st-gpu_free); gpu_free=st+jit(s.gpu*w,s.noise)*drift(ar2); if(s.overlap) gpu_free=std::max(gpu_free,t+3.); F[f].gpu=gpu_free; F[f].arr=1e18; F[f].sig=t+1.0; }
    if(ps==2&&t>=F[f].sig&&(f<3||F[f-2].gpu<=t)){ F[f].arr=std::max(F[f].gpu,t)+s.link; ++frames; if(t>=s.blind_from&&t<s.blind_to){g.row=0;g.F=f;} else g.announced(f,f_tick,t); if(mode==0||(mode==1&&!g.ready(t))){hold_to=t+60; ps=3;} else {ps=0; rel_t=t; c.released(f+1,t);} }
    while(arrived<f&&F[arrived+1].arr<=t&&F[arrived+1].arr>0&&F[arrived+1].arr<1e17){++arrived; c.arrived(arrived,t); g.arrived(arrived,t); if(t>2000)d1.push_back(F[arrived].gpu-F[arrived].tick);}
    if(nb&&latched==0&&t>=latch_at&&arrived>nf){latched=arrived; cq=std::max(cq,t)+s.copy;}
    if(nb&&t>=n_end){nb=false; c.ended(nf,t); g.pictured(nf,t); if(t>2000){d2.push_back(t-F[nf].tick); ends.push_back(t); began.push_back(F[nf].tick);} }
    if(!nb){ unsigned long long p=0; bool cp=false; if(latched>taken&&arrived-latched<=1){p=latched;cp=true;} else if(arrived>taken)p=arrived; latched=0;
      if(p){ if(taken&&t>2000){passed+=p-taken-1; ++came; if(!cp||t-c.ended_at>.2)++late;} double sub=t+s.turn;  g.taken(p,sub,sub-c.ended_at,s.copy); double wk=jit(s.nr,s.noise*.6); if(!cp)cq=std::max(cq,sub)+s.copy; double wt=std::max(0.,cq-sub); taken=nf=p; nb=true; n_end=sub+wt+wk; latch_at=sub+std::max(0.,est-s.copy-1.5); est=wk; c.began(p,sub,s.copy);} else if(t>2000)nidle+=DT; }
  }
  auto mean=[](std::vector<double>&v){double m=0;for(double x:v)m+=x;return v.empty()?0:m/v.size();}; double sp=(END-2000)/1000; double gm=0,gv=0; for(size_t i=1;i<ends.size();++i)gm+=ends[i]-ends[i-1]; gm/=ends.size()-1; for(size_t i=1;i<ends.size();++i)gv+=std::pow(ends[i]-ends[i-1]-gm,2);
  std::vector<double> ds; double off=0,v0=0,v1=0; for(size_t i=1;i<began.size();++i){ds.push_back(began[i]-began[i-1]); off+=std::fabs(ends[i]-ends[i-1]-ds.back());} const double dm=mean(ds); for(size_t i=0;i<ds.size();++i){v0+=(ds[i]-dm)*(ds[i]-dm); if(i)v1+=(ds[i]-dm)*(ds[i-1]-dm);}
  return {ends.size()/sp,mean(d1),mean(d2),100.*passed/std::max<double>(1,passed+ends.size()),gidle/std::max<size_t>(1,d1.size()),100*nidle/(END-2000),holdsum/std::max(1l,frames),std::sqrt(gv/ends.size()),std::sqrt(v0/std::max<size_t>(1,ds.size())),v1/std::max(v0,1e-9),off/std::max<size_t>(1,ds.size()),100.*late/std::max(1l,came)};
}

int main()
{
    auto k = [](double v) { return [v](double) { return v; }; }; auto on = [](double) { return true; };
    auto wave = [](double v, double a) { return [v, a](double t) { return v * (1.0 + a * std::sin(t / 2300.0) + 0.5 * a * std::sin(t / 710.0)); }; };
    {   // The first build with FrameCapAuto on the user's rig, 2026-12-29 11:37 (5120x2160, vectors 4096x1728): 30.5 - 32.6 fps with 1 - 3 % missed.
        // The simulator is about a tenth too kind there. With one look a run depends on luck (33 - 38 fps), so this is the mean of 24.
        const scene rig = { "", k(6), wave(24.5, .08), k(17.3), 12.2, 4.0, .08, on }, slow = { "", k(6), wave(34, .08), k(17.3), 12.2, 4.0, .08, on };
        auto both = [&](const char *name, const scene &z, result (&a)[2])
        {
            int better = 0; printf("%s, mean of 24 runs\n", name); a[0] = a[1] = result{};
            for (unsigned s = 0; s < 24; ++s)
            {
                double fps[2];
                for (int m = 0; m < 2; ++m) { ARRIVAL = m == 1; const result r = run(z, 2, 0, 60.0, 100 + s); fps[m] = r.neural; a[m].neural += r.neural / 24; a[m].missed += r.missed / 24; a[m].delay += r.delay / 24; a[m].gap_sd += r.gap_sd / 24; }
                better += fps[1] > fps[0];
            }
            for (int m = 0; m < 2; ++m) printf("  %-26s neural %5.1f fps | missed %4.1f%% | delay %5.1f ms | uneven %4.1f ms\n", m ? "copy starts on arrival" : "one look per frame", a[m].neural, a[m].missed, a[m].delay, a[m].gap_sd);
            return better;
        };
        result a[2]; int n = both("the rig, 5120x2160 with the game's DLSS at 4096x1728", rig, a);
        check(a[0].neural > 32.0 && a[0].neural < 38.0 && a[0].missed > 1.0, "the simulator no longer resembles the measured run");
        check(n >= 22 && a[1].neural > a[0].neural * 1.08 && a[1].missed < 1.0 && a[1].delay < a[0].delay + 3.0, "starting the copy on arrival brings nothing");
        both("the same, the game's card is the limit", slow, a);
        check(a[1].neural > a[0].neural * 0.99 && a[1].delay < a[0].delay + 1.0, "starting the copy on arrival costs something when the game's card is the limit");
    }
    {   // 2026-12-29 13:09, 3840x1600: the bridge was slow to pick frames up while the level was still loading. The controller took those
        // 12 ms for the card's own, let every later frame go that much too late - and a frame that comes late says nothing about the
        // card, so the number stayed for the whole session: 44 - 47 fps with the neural card half idle.
        ARRIVAL = true; const scene slow_start = { "", k(5), wave(14, .08), k(11), 2.5, 1.1, .08, on, [](double t) { return t < 1500.0 ? 25.0 : 0.8; } }; scene clean = slow_start; clean.turn = k(0.8);
        result a{}, b{}; for (unsigned s = 0; s < 12; ++s) { const result x = run(slow_start, 2, 0, 60.0, 200 + s), y = run(clean, 2, 0, 60.0, 200 + s); a.neural += x.neural / 12; a.delay += x.delay / 12; b.neural += y.neural / 12; b.delay += y.delay / 12; }
        printf("a slow first second and a half: %.1f fps, delay %.1f ms | without it: %.1f fps, %.1f ms\n", a.neural, a.delay, b.neural, b.delay);
        check(a.neural > b.neural * 0.98, "a slow start holds the game back for the rest of the session");
    }
    const scene S[] = {
        { "5120x2160, last night", k(6), wave(22, .08), k(17), 9.4, 3.6, .08, on },
        { "3840x1600 Performance", k(6), wave(17.5, .08), k(12), 6.5, 2.9, .08, on },
        { "3840x1600 Balanced", k(6), wave(17.5, .08), k(18), 6.5, 2.9, .08, on },
        { "the game's card is slower", k(6), wave(30, .06), k(16), 4.8, 2.4, .06, on },
        { "the CPU is slower", k(27), k(14), k(16), 4.8, 2.4, .06, on },
        { "heavy and light scenes in turn", k(6), [](double t) { return ((int)(t / 6000) & 1) ? 30.0 : 16.0; }, k(20), 5, 2.4, .08, on },
        { "a light game", k(3), k(6), k(11), 2.5, 1.2, .08, on },
        { "neural stage off half the time", k(6), k(18), k(22), 5, 2.4, .08, [](double t) { return ((int)(t / 5000) & 1) == 0; } },
    };
    int i = 0;
    for (const scene &sc : S)
    {
        printf("%s\n", sc.name); result r[4]; const char *n[4] = { "no useful cap", "fixed 40", "fixed 30", "automatic" };
        for (int m = 0; m < 4; ++m)
        {
            r[m] = run(sc, m == 0 ? 0 : m == 3 ? 2 : 1, m == 1 ? 40 : 30, 60.0);
            printf("  %-14s game %5.1f  neural %5.1f fps | missed %5.1f%% | delay %5.1f ms, 95%% %5.1f | uneven %4.1f ms | neural card idle %4.1f%%\n", n[m], r[m].game, r[m].neural, r[m].missed, r[m].delay, r[m].p95, r[m].gap_sd, r[m].idle);
        }
        const result &a = r[3], &z = r[0];
        if (i < 3) { check(a.missed < 1.0, "frames are still missed"); check(a.delay < z.delay - 10.0, "the delay did not come down"); check(a.neural > z.neural * 0.93, "the neural card is starved"); }
        if (i == 3) { check(a.delay < z.delay - 10.0, "the queue on the game's card is still there"); check(a.neural > z.neural * 0.97, "it costs frame rate when the game's card is the limit"); }
        if (i == 4) check(a.neural > z.neural * 0.98, "it costs frame rate when the CPU is the limit");
        if (i == 5) { check(a.missed < 2.0, "scene changes make it miss frames"); check(a.delay < z.delay, "scene changes make it slower than no cap"); }
        if (i == 6) { check(a.missed < 2.0, "a light game still floods the neural card"); check(a.neural > z.neural * 0.9, "a light game starves"); }
        if (i == 7) check(a.game > 30.0, "the game is held although the neural stage is off");
        ++i;
    }
    {   // PK9: where the game is held. Measured with the hold in Present, input to the game's card being done: 64 - 66 ms with the neural
        // card the limit, 73 - 82 ms with both near it, 36 - 37 ms in a menu.
        const chain near5070 = { 17, 6, 19.5, 22.8, 3.9, 1.8, .6, .08, .08 }, both = { 17, 6, 22.5, 22.8, 3.9, 1.8, .6, .08, .08 }, card = { 17, 6, 27, 22.8, 3.9, 1.8, .6, .08, .06 },
                    small = { 15, 5, 18.5, 12.5, 2.4, 1.2, .9, .08, .08 }, menu = { 8, 2, 4, 16.4, 3.7, 1.6, .5, .08, .05 }, cpu = { 30, 7, 15, 16, 3.9, 1.8, .6, .08, .05 };
        chain dropped = near5070, blind = near5070; dropped.drop = 37; blind.blind_from = 12000; blind.blind_to = 20000;
        struct { const char *name; chain z; double was_lo, was_hi, saves, fps; } C[] = {
            { "5120x2160, the neural card is the limit", near5070, 62, 70, 20, .99 }, { "5120x2160, both cards near their limit", both, 70, 84, 24, .985 }, { "5120x2160, the game's card is the limit", card, 0, 999, 30, .985 },
            { "3840x1600, the game's card is the limit", small, 0, 999, 22, .985 }, { "a menu", menu, 34, 42, 18, .99 }, { "the CPU is the limit", cpu, 0, 999, -1, .99 },
            { "one step in 37 is never shown", dropped, 0, 999, 14, .97 }, { "no numbers on the presents for eight seconds", blind, 0, 999, 14, .98 } };
        printf("where the game is held, mean of 12 runs\n");
        for (auto &x : C)
        {
            outcome r[2]{}; for (int m = 0; m < 2; ++m) for (unsigned i = 0; i < 12; ++i) { const outcome o = run_chain(x.z, m, 40, 50 + i); r[m].fps += o.fps / 12; r[m].card += o.card / 12; r[m].total += o.total / 12; r[m].missed += o.missed / 12; r[m].sd += o.sd / 12; r[m].idle5090 += o.idle5090 / 12; }
            printf("  %-46s in Present %5.1f fps, input to card %5.1f, to picture %5.1f ms | at the step %5.1f fps, %5.1f, %5.1f ms, missed %.1f%%, uneven %.1f (was %.1f), card without work %.1f ms (was %.1f)\n", x.name, r[0].fps, r[0].card, r[0].total, r[1].fps, r[1].card, r[1].total, r[1].missed, r[1].sd, r[0].sd, r[1].idle5090, r[0].idle5090);
            check(r[0].card > x.was_lo && r[0].card < x.was_hi, "the simulated game no longer resembles the measured one");
            check(r[0].total - r[1].total > x.saves, "holding the step does not save what it should"); check(r[1].fps > r[0].fps * x.fps, "holding the step costs frame rate");
            check(r[1].missed < r[0].missed + 1.0, "holding the step loses frames"); check(r[1].sd < r[0].sd * 1.25 + .3 || x.z.drop, "holding the step makes it uneven");   // a step that is never shown is a gap either way
        }
    }
    {   // PK12: the steps in turn. Measured in the 16:16 run of 2026-12-29: 40 and 15 ms from step to step where the game's card is the limit.
        const chain calm = { 20, 8, 24.5, 22.8, 3.9, 1.8, .6, .04, .03 }, near5070 = { 17, 6, 19.5, 22.8, 3.9, 1.8, .6, .08, .08 }, card = { 17, 6, 27, 22.8, 3.9, 1.8, .6, .08, .06 }, small = { 15, 5, 18.5, 12.5, 2.4, 1.2, .9, .08, .08 },
                    menu = { 8, 2, 4, 16.4, 3.7, 1.6, .5, .08, .05 }, cpu = { 30, 7, 15, 16, 3.9, 1.8, .6, .08, .05 }; chain dropped = near5070; dropped.drop = 37;
        struct { const char *name; chain z; } C[] = { { "the game's card is the limit, a calm scene", calm }, { "the game's card is the limit", card }, { "the neural card is the limit", near5070 }, { "3840x1600", small }, { "a menu", menu }, { "the CPU is the limit", cpu }, { "one step in 37 is never shown", dropped } };
        printf("steps kept even, mean of 12 runs\n"); int i = 0;
        for (auto &x : C)
        {
            outcome r[2]{}; for (int m = 0; m < 2; ++m) for (unsigned k = 0; k < 12; ++k) { const outcome o = run_chain(x.z, m + 1, 40, 50 + k); r[m].fps += o.fps / 12; r[m].total += o.total / 12; r[m].missed += o.missed / 12; r[m].sd += o.sd / 12; r[m].step_sd += o.step_sd / 12; r[m].turns += o.turns / 12; r[m].off += o.off / 12; }
            printf("  %-44s %5.1f -> %5.1f fps, to picture %5.1f -> %5.1f ms, steps vary by %.1f -> %.1f ms (in turn %5.2f -> %5.2f), world against screen %.1f -> %.1f ms, pictures uneven %.1f -> %.1f\n", x.name, r[0].fps, r[1].fps, r[0].total, r[1].total,
                   r[0].step_sd, r[1].step_sd, r[0].turns, r[1].turns, r[0].off, r[1].off, r[0].sd, r[1].sd);
            check(r[1].fps > r[0].fps * .99, "even steps cost frame rate"); check(r[1].total < r[0].total + .5, "even steps cost delay"); check(r[1].missed < r[0].missed + .5, "even steps lose frames"); check(r[1].off < r[0].off + .1, "even steps do not help the world keep time");
            if (i++ == 0) { check(r[0].step_sd > 3 && r[0].turns < -.8, "the simulator no longer shows the steps taking turns"); check(r[1].step_sd < 1.2 && r[1].turns > 0 && r[1].off < r[0].off * .5, "the steps still take turns"); }
        }
    }
    {   // PK19, the bend alone: from one frame to the next 25 ms, whenever its step began - until 18 ms before the frame before it was there
        std::mt19937 rng(5); std::normal_distribution<double> nd; double worst = 0; unsigned never = 0, moved = 0;
        for (int i = 0; i < 20; ++i)
        {
            mgpu::tiny::bend b; auto play = [&](double at, double x0, double spread, int n) { for (int k = 0; k < n; ++k) { const double x = x0 + spread * nd(rng); b.learn(x, 25.0 + std::max(0.0, x - at) + 1.6 * nd(rng) + (rng() % 40 == 0 ? 12.0 : 0.0)); } };
            play(-18, -23, 5, 1500); worst = std::max(worst, std::fabs(b.at() + 18.5));
            play(-24, -26, 5, 1500); moved += std::fabs(b.at() + 24.5) < 3.0;                       // a heavier scene
            mgpu::tiny::bend f; std::swap(b, f); play(-10, -30, 3, 1500); never += b.at() <= -19.0;  // nothing was ever seen past it: it must not say that later is fine
        }
        printf("the bend, 20 runs: %.1f ms off at worst, follows a change in %u, never says more than it saw in %u\n", worst, moved, never);
        check(worst <= 3.0, "it does not find the bend"); check(moved >= 18, "it does not follow"); check(never == 20, "it says more than it saw");
    }
    {   // PK20, the price alone: steps begin where it says, with the wobble a game has, and the scene changes every 1500 frames
        std::mt19937 rng(9); std::normal_distribution<double> nd; double worst = 0, sum = 0, off = 0; int n = 0, m = 0;
        for (int i = 0; i < 12; ++i)
        {
            mgpu::tiny::price p; double x = -26, wob = 0; for (int scene = 0; scene < 6; ++scene)
            {
                const double at = -16.0 - 3.0 * (double)(rng() % 5u), wide = 2.5 + .5 * (double)(rng() % 3u); auto cost = [&](double v) { return 1.0 / (1.0 + std::exp(-(v - at) / wide)); }; double seen = 0, said = 0; int k = 0;
                for (int f = 0; f < 1500; ++f)
                {
                    wob = .6 * wob + 2.2 * nd(rng); x = (p.known() ? p.room : -26.0) + wob; if (x > -1) x = -1; const double y = 25.0 + wide * std::log(1.0 + std::exp((x - at) / wide)) + 1.8 * nd(rng) + (rng() % 60 == 0 ? 15.0 : 0.0); p.learn(x, y, 24.0 + 2.0 * nd(rng), .25);
                    if (f >= 1000) { seen += cost(x); said += p.slope; ++k; }
                }
                sum += seen / k; ++n; worst = std::max(worst, std::fabs(seen / k - .25)); off += std::fabs(said - seen) / k; ++m;
            }
        }
        printf("the price, 72 scenes: steps begin where 1 ms later costs %.2f ms (asked for .25, %.2f off at worst), it says so to within %.2f\n", sum / n, worst, off / m);
        check(std::fabs(sum / n - .25) < .07 && worst < .35, "steps don't begin where the price is the one asked for"); check(off / m < .1, "it gets the price wrong");
        mgpu::tiny::price q; for (int f = 0; f < 3000; ++f) q.learn(-30.0 + 3 * nd(rng), 25.0 + nd(rng), 24.0, .25); check(q.slope < .15 && q.room <= q.usual + q.LATER + 1e-9, "a queue that never ends lets it run away"); q.gap(); q.learn(5, 25, 24, .25); q.learn(-30, 500, 24, .25); check(q.slope == q.slope && q.room > -60 && q.room < 0, "nonsense gets in");
    }
    {   // PK16, the tuner alone: pictures whose delay, idle time and evenness depend on the style, under noise as it was measured (2026-12-30)
        namespace T = mgpu::tiny; std::mt19937 rng(3); std::normal_distribution<double> nd;
        auto play = [&](T::tuner &u, const double (&delay)[4], const double (&idle)[4], double secs, double idle_all, unsigned &kept, unsigned &undone, unsigned &ended)
        {
            static double t = 1000.0, slow = 0.0;
            for (double e = t + secs * 1000.0; t < e;)
            {
                const unsigned k = u.now % T::FORE; const double id = std::max(0.0, idle_all + idle[k] + .8 * nd(rng)), d = 24.5 + id + 1.6 * nd(rng); t += d; slow = .985 * slow + .5 * nd(rng);
                T::change c{}; const unsigned w = u.picture(t, t - 66.0 - delay[k] - slow - 1.2 * nd(rng), id, c); if (w == 1u + T::KEPT) ++kept; if (w == 1u + T::UNDONE) ++undone; if (w) ++ended;
            }
        };
        const double closer[4] = { 12.0, 10.0, 7.0, 4.0 }, room[4] = { 9.0, 6.0, 8.5, 9.5 }, some[4] = { 0.0, .1, .2, .4 }, flat[4] = { 9, 9, 9, 9 }, none[4] = {}, worse[4] = { 9.0, 12.0, 13.0, 14.0 };
        unsigned right = 0, calm = 0, back = 0; double slowest = 0;
        for (int i = 0; i < 20; ++i)
        {
            unsigned k = 0, x = 0, n = 0; T::tuner a; double took = 0; while (took < 1200 && a.of[0].best % T::FORE != 3u) { play(a, closer, some, 10, 0, k, x, n); took += 10; } slowest = std::max(slowest, took);
            T::tuner r; play(r, room, some, 1200, 0, k, x, n); right += took < 1200 && r.of[0].best % T::FORE == 1u;
            k = x = 0; play(a, worse, some, 900, 0, k, x, n); back += a.of[0].best == 0u;                                  // what was best no longer is
            T::tuner b; k = x = n = 0; play(b, flat, none, 1200, 0, k, x, n); calm += k == 0u && x == 0u;
        }
        printf("the tuner, 20 runs each: finds the best timing in %u (%.0f s at most for the first), goes back when it no longer is in %u, leaves things alone when nothing helps in %u\n", right, slowest, back, calm);
        check(right >= 17, "it does not find the best timing"); check(back >= 19, "it stays with a timing that became worse"); check(calm >= 16, "it changes things for nothing");
        T::tuner g; unsigned k = 0, x = 0, n = 0; play(g, closer, some, 60, 6.0, k, x, n); check(g.kase == T::GAME_LIMIT, "it does not see that the game is the limit");
        // the limit moves every ten seconds: what was counted for the one waits for it to come back
        T::tuner s; double had = 0; for (int i = 0; i < 40; ++i) { play(s, closer, some, 10, (i & 1) ? 6.0 : 0.0, k, x, n); had = s.of[0].alone.n + s.of[1].alone.n; }
        printf("the limit moves every ten seconds for 400 s: %.0f comparisons in all, timings %u and %u\n", s.whole.n, s.of[0].best % T::FORE, s.of[1].best % T::FORE); check(s.whole.n >= 25 && had > 0 && (s.of[0].best % T::FORE == 3u || s.of[1].best % T::FORE == 3u), "it learns nothing while the limit moves");
    }
    {   // PK16 in the whole chain. What it says it brings has to be what it brings
        chain hard = { 17, 6, 19.5, 22.8, 3.9, 1.8, .6, .04, .08 }, both = hard, menu = { 8, 2, 4, 16.4, 3.7, 1.6, .5, .08, .05 }, cpu = { 30, 7, 15, 16, 3.9, 1.8, .6, .08, .05 }; hard.swing = both.swing = .1; both.gpu = 22.5; both.spike = 18;
        chain real = { 15.5, 7, 23.5, 23.5, 3.9, 1.8, .9, .04, .06 }, real_card = real; real.swing = real_card.swing = .09; real.spike = real_card.spike = 12; real.overlap = real_card.overlap = true; real_card.gpu = 27;
        struct { const char *name; chain z; double saves, says; } C[] = { { "the neural card is the limit", hard, -.6, 0 }, { "both cards near their limit", both, .7, 0 }, { "as measured, both near their limit", real, 2.2, 1.4 }, { "as measured, the game's is it", real_card, 5.0, 4.0 }, { "a menu", menu, -.6, 0 }, { "the CPU is the limit", cpu, -.6, 0 } };
        printf("learning while it runs, mean of 3 runs of 15 minutes\n");
        for (auto &x : C)
        {
            outcome r[2]{}; double says = 0, off0 = 0, off1 = 0; for (int m = 0; m < 2; ++m) for (unsigned i = 0; i < 3; ++i)
            {
                const outcome o = run_chain(x.z, 2 + m, 900, 70 + i); r[m].fps += o.fps / 3; r[m].total += o.total / 3; r[m].missed += o.missed / 3; r[m].off += o.off / 3; r[m].sd += o.sd / 3;
                if (m == 0) continue;
                const mgpu::tiny::facts &f = TINY->f; says += f.brings.delay / 3; off0 += f.off_rule / 3; off1 += f.off_own / 3; float sum = 0; for (float v : f.share) sum += v;
                check(f.seen > 20000 && std::fabs(sum - 1.0f) < .01f && f.changes >= f.kept && f.last_real > 0 && f.tests >= f.kept, "what it says about itself is not sound");
            }
            printf("  %-36s %5.2f -> %5.2f fps, to picture %5.2f -> %5.2f ms (it says %+.2f), pictures uneven %.2f -> %.2f, steps against pictures %.2f -> %.2f | off by %.2f ms, the forecast by %.2f\n", x.name, r[0].fps, r[1].fps, r[0].total, r[1].total, says, r[0].sd, r[1].sd, r[0].off, r[1].off, off0, off1);
            check(r[0].total - r[1].total > x.saves, "it does not save the delay it should"); check(r[1].fps > r[0].fps * (r[0].total - r[1].total > 8.0 ? .975 : .985), "it costs frame rate"); check(r[1].missed < .5, "it loses frames"); check(r[1].sd < r[0].sd + .45, "it makes the pictures uneven");
            if (x.says > 0) { check(off1 < off0 * .92, "the forecast is no better than the rule"); check(says < -x.says && std::fabs(says + r[0].total - r[1].total) < std::max(1.8, .3 * (r[0].total - r[1].total)), "it says it brings something else than it does"); }
        }
        mgpu::tiny::memory m; TINY->keep(m); static mgpu::tiny::ai next; check(next.recall(m) && next.f.before == TINY->f.seen + TINY->f.before && next.f.runs == TINY->f.runs + 1u, "what was learned is not remembered");
        next.on = true; next.reset(); check(next.f.before == m.seen && std::memcmp(next.mind.w, m.w, sizeof m.w) == 0 && next.tune.of[0].best == (m.best[0] & 255u) && std::fabs(next.margin - .1 * (m.best[0] >> 8)) < .01, "a new start forgets it");
        mgpu::tiny::memory old = m; old.best[0] = 6u; old.best[1] = 5u; old.sum = mgpu::tiny::ai::sum_of(old); check(next.recall(old) && next.f.before == m.seen && next.tune.of[1].best == mgpu::tiny::START, "what an earlier build learned is lost");
        m.w[7] += 1.0f; check(!next.recall(m), "a damaged memory is taken"); mgpu::tiny::memory z{}; check(!next.recall(z), "an empty one is taken");
    }
    controller c; check(c.due(5, 100.0) == 100.0, "it holds before it has measured anything");
    printf(bad ? "\n%d FAILED\n" : "\nall good\n", bad); return bad != 0;
}
