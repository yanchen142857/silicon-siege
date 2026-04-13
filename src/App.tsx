import { useState, useMemo, useEffect, useRef } from "react";
import type { CSSProperties } from "react";

/* =========================================================
   Silicon Siege — Interactive Presentation Demo (TypeScript)
   ========================================================= */

/* ---------- Types ---------- */
type NodeState = "attacker" | "defender" | "neutral";
type Phase = "Setup" | "Injection" | "Propagation" | "Conflict" | "Belief Update";
type PairId = 1 | 2 | 3;
type TopoKey = "chain" | "grid" | "ba";

interface GraphNode {
  id: string;
  x: number;
  y: number;
}
interface Topology {
  nodes: GraphNode[];
  edges: [string, string][];
  seedA: string;
  seedD: string;
}
interface NodeFlag {
  injected: boolean;
  propagated: boolean;
  conflict: boolean;
  side?: "A" | "D" | "C";
}
interface ConflictRecord {
  v: string;
  infA: number;
  infD: number;
  winner: NodeState;
}
interface PendingState {
  injA: string | null;
  injD: string | null;
  propA: string[];
  propD: string[];
  conflicts: ConflictRecord[];
}
type Adj = Record<string, string[]>;
type StateMap = Record<string, NodeState>;
type BeliefMap = Record<string, number>;
type FlagMap = Record<string, NodeFlag>;
type HistoryMap = Record<string, number[]>;
type NumMap = Record<string, number>;

/* ---------- Constants ---------- */
const PHASES: Phase[] = ["Setup", "Injection", "Propagation", "Conflict", "Belief Update"];

const STATE_COLORS: Record<NodeState, string> = {
  attacker: "#dc2626",
  defender: "#2563eb",
  neutral: "#9ca3af",
};
const BORDER_COLORS: Record<string, string> = {
  injected: "#eab308",
  propagated: "#16a34a",
  conflict: "#f97316",
};

const NODE_RADIUS = 22;
const SVG_W = 700;
const SVG_H = 460;

const LAMBDA = 0.3;
const ALPHA_BELIEF = 1.5;
const VISIBILITY_R = 2;
const K_PROP = 1;

/* ---------- Topology factory ---------- */
function makeChain(): Topology {
  const ids = ["N1", "N2", "N3", "N4", "N5"];
  const xs = [110, 250, 390, 530, 660];
  const nodes: GraphNode[] = ids.map((id, i) => ({ id, x: xs[i], y: SVG_H / 2 }));
  const edges: [string, string][] = [["N1","N2"],["N2","N3"],["N3","N4"],["N4","N5"]];
  return { nodes, edges, seedA: "N1", seedD: "N5" };
}

function makeGrid(): Topology {
  const nodes: GraphNode[] = [];
  const startX = 180, startY = 80, gap = 150;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      nodes.push({ id: `G${r}${c}`, x: startX + c * gap, y: startY + r * gap });
    }
  }
  const edges: [string, string][] = [];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      if (c < 2) edges.push([`G${r}${c}`, `G${r}${c+1}`]);
      if (r < 2) edges.push([`G${r}${c}`, `G${r+1}${c}`]);
    }
  }
  return { nodes, edges, seedA: "G00", seedD: "G22" };
}

function makeBA(): Topology {
  const nodes: GraphNode[] = [
    { id: "H",  x: 360, y: 230 },
    { id: "S",  x: 540, y: 230 },
    { id: "P1", x: 200, y: 100 },
    { id: "P2", x: 360, y: 70  },
    { id: "P3", x: 520, y: 90  },
    { id: "P4", x: 640, y: 150 },
    { id: "P5", x: 660, y: 320 },
    { id: "P6", x: 520, y: 380 },
    { id: "P7", x: 360, y: 400 },
    { id: "P8", x: 200, y: 380 },
    { id: "P9", x: 100, y: 250 },
    { id: "P10",x: 200, y: 200 },
  ];
  const edges: [string, string][] = [
    ["H","S"],
    ["H","P1"],["H","P2"],["H","P7"],["H","P8"],["H","P10"],["H","P9"],
    ["S","P3"],["S","P4"],["S","P5"],["S","P6"],
    ["P1","P10"],["P2","P3"],["P7","P8"],["P9","P10"],
  ];
  return { nodes, edges, seedA: "P9", seedD: "P4" };
}

const TOPOLOGIES: Record<TopoKey, { name: string; build: () => Topology }> = {
  chain: { name: "Chain (5)",    build: makeChain },
  grid:  { name: "Grid (3×3)",   build: makeGrid  },
  ba:    { name: "BA-like (12)", build: makeBA    },
};

/* ---------- Graph helpers ---------- */
function buildAdj(nodes: GraphNode[], edges: [string, string][]): Adj {
  const adj: Adj = {};
  nodes.forEach(n => { adj[n.id] = []; });
  edges.forEach(([a,b]) => { adj[a].push(b); adj[b].push(a); });
  return adj;
}
function bfsDist(start: string, adj: Adj): NumMap {
  const dist: NumMap = { [start]: 0 };
  const q: string[] = [start];
  while (q.length) {
    const u = q.shift() as string;
    for (const v of adj[u]) if (!(v in dist)) { dist[v] = dist[u] + 1; q.push(v); }
  }
  return dist;
}
function distToSet(v: string, set: string[], adj: Adj): number {
  if (set.length === 0) return Infinity;
  const dist = bfsDist(v, adj);
  let best = Infinity;
  for (const s of set) if (dist[s] !== undefined && dist[s] < best) best = dist[s];
  return best;
}
function clusteringCoef(v: string, adj: Adj): number {
  const nbrs = adj[v];
  if (nbrs.length < 2) return 0;
  let links = 0;
  for (let i = 0; i < nbrs.length; i++)
    for (let j = i+1; j < nbrs.length; j++)
      if (adj[nbrs[i]].includes(nbrs[j])) links++;
  return (2 * links) / (nbrs.length * (nbrs.length - 1));
}
function approxBetweenness(nodes: GraphNode[], adj: Adj): NumMap {
  const bw: NumMap = {}; nodes.forEach(n => { bw[n.id] = 0; });
  const ids = nodes.map(n => n.id);
  for (const s of ids) {
    const dist: NumMap = { [s]: 0 };
    const preds: Record<string, string[]> = {}; ids.forEach(i => preds[i] = []);
    const sigma: NumMap = {}; ids.forEach(i => sigma[i] = 0); sigma[s] = 1;
    const order: string[] = [];
    const q: string[] = [s];
    while (q.length) {
      const u = q.shift() as string; order.push(u);
      for (const w of adj[u]) {
        if (!(w in dist)) { dist[w] = dist[u] + 1; q.push(w); }
        if (dist[w] === dist[u] + 1) { sigma[w] += sigma[u]; preds[w].push(u); }
      }
    }
    const delta: NumMap = {}; ids.forEach(i => delta[i] = 0);
    for (let i = order.length - 1; i >= 0; i--) {
      const w = order[i];
      for (const u of preds[w]) delta[u] += (sigma[u] / sigma[w]) * (1 + delta[w]);
      if (w !== s) bw[w] += delta[w];
    }
  }
  return bw;
}
function visibilityNbhd(controlSet: string[], adj: Adj, r: number): Set<string> {
  const visible = new Set<string>();
  for (const start of controlSet) {
    const d = bfsDist(start, adj);
    for (const v in d) if (d[v] <= r) visible.add(v);
  }
  return visible;
}

/* ---------- Strategy logic ---------- */
function pickInjection(
  nodes: GraphNode[], adj: Adj,
  ownSet: string[], oppSet: string[], neutralIds: string[],
  pair: PairId, betweenness: NumMap
): string | null {
  if (neutralIds.length === 0) return null;
  const scoreFns: Record<PairId, (v: string) => number> = {
    1: (v) => adj[v].length,
    2: (v) => betweenness[v] || 0,
    3: (v) =>
      0.5 * Math.min(distToSet(v, ownSet, adj), 99)
      + 0.3 * adj[v].length
      - 0.2 * Math.min(distToSet(v, oppSet, adj), 99),
  };
  const scoreFn = scoreFns[pair];
  let best: string | null = null, bestScore = -Infinity;
  for (const v of neutralIds) {
    const s = scoreFn(v);
    if (s > bestScore) { bestScore = s; best = v; }
  }
  return best;
}

function pickPropagation(
  adj: Adj, ownSet: string[], oppSet: string[],
  neutralIds: string[], pair: PairId, beliefs: BeliefMap,
  k: number, r: number
): string[] {
  const visible = visibilityNbhd(ownSet, adj, r);
  const candidates = neutralIds.filter(v => visible.has(v));
  if (candidates.length === 0) return [];
  const scoreFns: Record<PairId, (v: string) => number> = {
    1: (v) => adj[v].length,
    2: (v) => clusteringCoef(v, adj),
    3: (v) =>
      -Math.min(distToSet(v, oppSet, adj), 99)
      - ALPHA_BELIEF * (beliefs[v] ?? 0.5),
  };
  const scoreFn = scoreFns[pair];
  return candidates
    .map(v => ({ v, s: scoreFn(v) }))
    .sort((a,b) => b.s - a.s)
    .slice(0, k)
    .map(x => x.v);
}

/* ---------- Belief update ---------- */
function updateBeliefs(
  nodes: GraphNode[], adj: Adj, statesAfter: StateMap,
  beliefsBefore: BeliefMap, attackerVisible: Set<string>
): BeliefMap {
  const next: BeliefMap = {};
  for (const n of nodes) {
    const v = n.id;
    if (attackerVisible.has(v)) {
      next[v] = statesAfter[v] === "defender" ? 1 : statesAfter[v] === "attacker" ? 0 : 0.5;
    } else {
      const deg = adj[v].length || 1;
      const nbrD = adj[v].filter(u => statesAfter[u] === "defender").length;
      const rho = nbrD / deg;
      const prior = beliefsBefore[v] ?? 0.5;
      next[v] = (1 - LAMBDA) * prior + LAMBDA * rho;
    }
  }
  return next;
}

/* ---------- Main App ---------- */
export default function App() {
  const [topoKey, setTopoKey] = useState<TopoKey>("ba");
  const [pair, setPair] = useState<PairId>(3);

  const topo = useMemo(() => TOPOLOGIES[topoKey].build(), [topoKey]);
  const adj  = useMemo(() => buildAdj(topo.nodes, topo.edges), [topo]);
  const betweenness = useMemo(() => approxBetweenness(topo.nodes, adj), [topo, adj]);

  const [round, setRound] = useState(1);
  const [phaseIndex, setPhaseIndex] = useState(0);
  const [states, setStates] = useState<StateMap>({});
  const [beliefs, setBeliefs] = useState<BeliefMap>({});
  const [flags, setFlags] = useState<FlagMap>({});
  const [history, setHistory] = useState<HistoryMap>({});
  const [selected, setSelected] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [phaseLog, setPhaseLog] = useState("");

  const pendingRef = useRef<PendingState>({
    injA: null, injD: null, propA: [], propD: [], conflicts: [],
  });

  useEffect(() => { hardReset(); /* eslint-disable-next-line */ }, [topoKey, pair]);

  function blankFlags(): FlagMap {
    const f: FlagMap = {};
    for (const n of topo.nodes) f[n.id] = { injected:false, propagated:false, conflict:false };
    return f;
  }
  function idsOf(s: StateMap, kind: NodeState): string[] {
    return topo.nodes.map(n => n.id).filter(id => s[id] === kind);
  }

  function hardReset() {
    const s: StateMap = {}, b: BeliefMap = {}, f: FlagMap = {}, h: HistoryMap = {};
    for (const n of topo.nodes) {
      s[n.id] = n.id === topo.seedA ? "attacker"
              : n.id === topo.seedD ? "defender"
              : "neutral";
      b[n.id] = n.id === topo.seedA ? 0 : n.id === topo.seedD ? 1 : 0.5;
      f[n.id] = { injected:false, propagated:false, conflict:false };
      h[n.id] = [b[n.id]];
    }
    setStates(s); setBeliefs(b); setFlags(f); setHistory(h);
    setRound(1); setPhaseIndex(0); setSelected(null); setPlaying(false);
    pendingRef.current = { injA:null, injD:null, propA:[], propD:[], conflicts:[] };
    setPhaseLog(`Initial state. Attacker seed = ${topo.seedA}, Defender seed = ${topo.seedD}.`);
  }

  function advancePhase() {
    const cur = PHASES[phaseIndex];

    if (cur === "Setup") {
      const ownA = idsOf(states, "attacker");
      const ownD = idsOf(states, "defender");
      const neu  = idsOf(states, "neutral");
      const injA = pickInjection(topo.nodes, adj, ownA, ownD, neu, pair, betweenness);
      const injD = pickInjection(topo.nodes, adj, ownD, ownA,
        neu.filter(x => x !== injA), pair, betweenness);

      const nf = blankFlags();
      if (injA) nf[injA] = { ...nf[injA], injected:true, side:"A" };
      if (injD) nf[injD] = { ...nf[injD], injected:true, side: nf[injD].injected ? "C" : "D" };

      pendingRef.current.injA = injA;
      pendingRef.current.injD = injD;
      setFlags(nf);
      setPhaseIndex(1);
      setPhaseLog(
        `Human Injection — Attacker seeds ${injA ?? "—"}, Defender seeds ${injD ?? "—"}. ` +
        `These act as launchpads for AI propagation in the same round.`
      );
      return;
    }

    if (cur === "Injection") {
      const { injA, injD } = pendingRef.current;
      const extA = [...idsOf(states, "attacker"), ...(injA ? [injA] : [])];
      const extD = [...idsOf(states, "defender"), ...(injD ? [injD] : [])];
      const neutralForProp = topo.nodes
        .map(n => n.id)
        .filter(v => states[v] === "neutral" && v !== injA && v !== injD);

      const propA = pickPropagation(adj, extA, extD, neutralForProp, pair, beliefs, K_PROP, VISIBILITY_R);
      const propD = pickPropagation(adj, extD, extA, neutralForProp, pair, beliefs, K_PROP, VISIBILITY_R);

      pendingRef.current.propA = propA;
      pendingRef.current.propD = propD;

      const nf: FlagMap = { ...flags };
      for (const v of propA) nf[v] = { ...nf[v], propagated:true, side: nf[v].propagated ? "C" : "A" };
      for (const v of propD) {
        const already = nf[v]?.propagated;
        nf[v] = { ...nf[v], propagated:true, side: already ? "C" : "D" };
      }
      setFlags(nf);
      setPhaseIndex(2);
      setPhaseLog(
        `AI Propagation — Attacker AI targets {${propA.join(", ") || "—"}}, ` +
        `Defender AI targets {${propD.join(", ") || "—"}} within visibility r=${VISIBILITY_R}.`
      );
      return;
    }

    if (cur === "Propagation") {
      const { injA, injD, propA, propD } = pendingRef.current;
      const A_set = new Set<string>([...(injA?[injA]:[]), ...propA]);
      const D_set = new Set<string>([...(injD?[injD]:[]), ...propD]);

      const ownA_now = idsOf(states, "attacker");
      const ownD_now = idsOf(states, "defender");

      const newStates: StateMap = { ...states };
      const conflicts: ConflictRecord[] = [];
      const conflictNodes = new Set<string>();
      const allTouched = new Set<string>([...A_set, ...D_set]);

      for (const v of allTouched) {
        const inA = A_set.has(v), inD = D_set.has(v);
        if (inA && !inD) newStates[v] = "attacker";
        else if (inD && !inA) newStates[v] = "defender";
        else if (inA && inD) {
          const infA = adj[v].filter(u => ownA_now.includes(u) || A_set.has(u)).length;
          const infD = adj[v].filter(u => ownD_now.includes(u) || D_set.has(u)).length;
          let winner: NodeState;
          if (infA > infD) winner = "attacker";
          else if (infD > infA) winner = "defender";
          else winner = "neutral";
          newStates[v] = winner;
          conflicts.push({ v, infA, infD, winner });
          conflictNodes.add(v);
        }
      }

      const nf: FlagMap = { ...flags };
      for (const v of conflictNodes) nf[v] = { ...nf[v], conflict:true };
      pendingRef.current.conflicts = conflicts;

      setStates(newStates);
      setFlags(nf);
      setPhaseIndex(3);
      setPhaseLog(
        conflicts.length
          ? `Conflict Resolution — ${conflicts.length} contested node(s): ` +
            conflicts.map(c => `${c.v} (A:${c.infA} vs D:${c.infD} → ${c.winner})`).join("; ")
          : `No direct conflict this round. Both sides expanded uncontested.`
      );
      return;
    }

    if (cur === "Conflict") {
      const ownA_after = idsOf(states, "attacker");
      const visibleToAttacker = visibilityNbhd(ownA_after, adj, VISIBILITY_R);
      const newBeliefs = updateBeliefs(topo.nodes, adj, states, beliefs, visibleToAttacker);

      const nh: HistoryMap = { ...history };
      for (const n of topo.nodes) {
        nh[n.id] = [...(nh[n.id] || []), newBeliefs[n.id]];
      }

      setBeliefs(newBeliefs);
      setHistory(nh);
      setPhaseIndex(4);
      setPhaseLog(
        `Bayesian Belief Update — Attacker refreshes b_A(v) over ${topo.nodes.length - visibleToAttacker.size} ` +
        `unobserved node(s) using λ=${LAMBDA} and hostile-neighbour density ρ_D(v).`
      );
      return;
    }

    if (cur === "Belief Update") {
      const aFrac = idsOf(states,"attacker").length / topo.nodes.length;
      const dFrac = idsOf(states,"defender").length / topo.nodes.length;
      if (aFrac >= 0.6 || dFrac >= 0.6 || idsOf(states,"neutral").length === 0) {
        setPlaying(false);
        const winner = aFrac > dFrac ? "Attacker" : dFrac > aFrac ? "Defender" : "Draw";
        setPhaseLog(`Game over — ${winner} wins. (A=${(aFrac*100).toFixed(0)}%, D=${(dFrac*100).toFixed(0)}%)`);
        return;
      }
      setRound(r => r + 1);
      setPhaseIndex(0);
      setFlags(blankFlags());
      pendingRef.current = { injA:null, injD:null, propA:[], propD:[], conflicts:[] };
      setPhaseLog(`Round ${round + 1} begins. Click Next Phase to continue.`);
      return;
    }
  }

  /* Auto-play */
  useEffect(() => {
    if (!playing) return;
    const t = setTimeout(() => advancePhase(), 1200);
    return () => clearTimeout(t);
    // eslint-disable-next-line
  }, [playing, phaseIndex, round]);

  /* Derived */
  const phase = PHASES[phaseIndex];
  const counts = useMemo(() => {
    let a=0,d=0,n=0;
    for (const id of Object.keys(states)) {
      if (states[id]==="attacker") a++;
      else if (states[id]==="defender") d++;
      else n++;
    }
    return { a, d, n };
  }, [states]);

  const beliefList = useMemo(() => {
    return topo.nodes
      .map(n => n.id)
      .filter(id => states[id] === "neutral")
      .map(id => ({ id, value: beliefs[id] ?? 0.5, hist: history[id] || [] }));
  }, [topo, states, beliefs, history]);

  const visibleSet = useMemo(() => {
    return visibilityNbhd(idsOf(states, "attacker"), adj, VISIBILITY_R);
    // eslint-disable-next-line
  }, [states, adj]);

  return (
    <div style={S.root}>
      {/* LEFT: graph */}
      <div style={S.left}>
        <div style={S.gridBg} />
        <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} style={S.svg}>
          {topo.edges.map(([a,b], i) => {
            const A = topo.nodes.find(n => n.id === a)!;
            const B = topo.nodes.find(n => n.id === b)!;
            return (
              <line key={i} x1={A.x} y1={A.y} x2={B.x} y2={B.y}
                stroke="#334155" strokeWidth={3} strokeLinecap="round" />
            );
          })}
          {topo.nodes.map(n => {
            const f = flags[n.id] || { injected:false, propagated:false, conflict:false };
            const st = states[n.id] || "neutral";
            const fill = STATE_COLORS[st];
            const borderFlag = f.conflict ? "conflict"
                              : f.propagated ? "propagated"
                              : f.injected ? "injected" : null;
            const border = borderFlag ? BORDER_COLORS[borderFlag] : null;
            const isSel = selected === n.id;
            const inFog = !visibleSet.has(n.id);
            return (
              <g key={n.id} style={{cursor:"pointer"}} onClick={() => setSelected(n.id)}>
                {inFog && (
                  <circle cx={n.x} cy={n.y} r={NODE_RADIUS+8}
                    fill="none" stroke="#475569" strokeWidth={1} strokeDasharray="3 3" opacity={0.5}/>
                )}
                {border && (
                  <circle cx={n.x} cy={n.y} r={NODE_RADIUS+5}
                    fill="none" stroke={border} strokeWidth={4} />
                )}
                {isSel && (
                  <circle cx={n.x} cy={n.y} r={NODE_RADIUS+11}
                    fill="none" stroke="#a78bfa" strokeWidth={2}/>
                )}
                <circle cx={n.x} cy={n.y} r={NODE_RADIUS} fill={fill}
                  style={{filter:"drop-shadow(0 2px 6px rgba(0,0,0,0.3))", transition:"fill .3s"}}/>
                <text x={n.x} y={n.y} textAnchor="middle" dominantBaseline="central"
                  fill="#fff" fontSize="12" fontWeight="700"
                  style={{pointerEvents:"none", userSelect:"none"}}>
                  {n.id}
                </text>
              </g>
            );
          })}
        </svg>
        <div style={S.bottomBar}>
          <span><b>Round</b> {round}</span>
          <span><b>Phase</b> <span style={{color:"#a78bfa"}}>{phase}</span></span>
          <span style={{color:"#dc2626"}}>● Attacker {counts.a}</span>
          <span style={{color:"#2563eb"}}>● Defender {counts.d}</span>
          <span style={{color:"#9ca3af"}}>● Neutral {counts.n}</span>
        </div>
      </div>

      {/* RIGHT: panel */}
      <div style={S.right}>
        <div>
          <h2 style={S.title}>Silicon Siege</h2>
          <p style={S.subtitle}>Hybrid Human–AI Adversarial Network Demo</p>
        </div>

        <div style={S.card}>
          <div style={S.sectionTitle}>Scenario</div>
          <div style={{display:"flex", gap:6, marginBottom:10}}>
            {(Object.entries(TOPOLOGIES) as [TopoKey, {name:string;build:()=>Topology}][]).map(([k,v]) => (
              <button key={k} onClick={() => setTopoKey(k)}
                style={k===topoKey ? S.tabActive : S.tab}>{v.name}</button>
            ))}
          </div>
          <div style={{display:"flex", gap:6}}>
            {([1,2,3] as PairId[]).map(p => (
              <button key={p} onClick={() => setPair(p)}
                style={p===pair ? S.tabActive : S.tab}>Pair {p}</button>
            ))}
          </div>
          <div style={{fontSize:11, color:"#94a3b8", marginTop:8, lineHeight:1.5}}>
            {pair===1 && "Pair 1 — MaxDegree injection + Greedy expansion (hub-driven)"}
            {pair===2 && "Pair 2 — Betweenness injection + Clustering expansion (bridge-control)"}
            {pair===3 && "Pair 3 — Support seeding + Bayesian boundary-push (frontier)"}
          </div>
        </div>

        <div style={S.card}>
          <div style={{display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:8}}>
            <div style={S.sectionTitle}>Phase</div>
            <div style={{fontSize:11, color:"#94a3b8"}}>{phaseIndex+1} / {PHASES.length}</div>
          </div>
          <div style={{display:"flex", gap:3, marginBottom:10}}>
            {PHASES.map((p,i) => (
              <div key={p} style={{
                flex:1, height:5, borderRadius:3,
                background: i <= phaseIndex ? "#818cf8" : "#334155",
                transition:"background .3s"
              }}/>
            ))}
          </div>
          <div style={{fontSize:12, color:"#cbd5e1", lineHeight:1.55, minHeight:60}}>
            {phaseLog}
          </div>
        </div>

        <div style={{display:"flex", gap:8, flexWrap:"wrap"}}>
          <button onClick={advancePhase} style={S.btnPrimary}>Next Phase →</button>
          <button onClick={() => setPlaying(p => !p)} style={S.btnSecondary}>
            {playing ? "⏸ Pause" : "▶ Play"}
          </button>
          <button onClick={hardReset} style={S.btnSecondary}>↺ Reset</button>
        </div>

        {selected && (
          <div style={S.card}>
            <div style={S.sectionTitle}>Node {selected}</div>
            {(() => {
              const st = states[selected];
              const b = beliefs[selected] ?? 0.5;
              const f = flags[selected] || { injected:false, propagated:false, conflict:false };
              const deg = adj[selected]?.length || 0;
              const obs = visibleSet.has(selected);
              return (
                <div style={{fontSize:12, lineHeight:1.7, color:"#cbd5e1"}}>
                  <div>State: <b style={{color:STATE_COLORS[st]}}>{st}</b></div>
                  <div>Degree: <b>{deg}</b> · Neighbors: {adj[selected].join(", ")}</div>
                  <div>Belief b<sub>A</sub>(v): <b>{b.toFixed(3)}</b> {obs ? "(observed)" : "(inferred via fog)"}</div>
                  <div>This round: {f.injected && "💉 injection "} {f.propagated && "🌿 propagation "} {f.conflict && "⚔ conflict "} {(!f.injected && !f.propagated && !f.conflict) && "—"}</div>
                </div>
              );
            })()}
          </div>
        )}

        <div style={S.card}>
          <div style={S.sectionTitle}>Beliefs (neutral nodes)</div>
          <div style={{fontSize:11, color:"#64748b", marginBottom:8}}>
            b<sub>A</sub>(v) ∈ [0,1] — attacker's estimate that v is defender-controlled. Sparkline = history across rounds.
          </div>
          <div style={{display:"flex", flexDirection:"column", gap:6, maxHeight:200, overflowY:"auto"}}>
            {beliefList.length === 0 ? (
              <div style={{fontSize:12, color:"#64748b"}}>No neutral nodes left.</div>
            ) : beliefList.map(b => (
              <BeliefRow key={b.id} id={b.id} value={b.value} hist={b.hist}
                onClick={() => setSelected(b.id)} selected={selected===b.id}/>
            ))}
          </div>
        </div>

        <div style={S.card}>
          <div style={S.sectionTitle}>Legend</div>
          <div style={{display:"grid", gridTemplateColumns:"1fr 1fr", gap:6, fontSize:12}}>
            <Leg color="#dc2626" label="Attacker"/>
            <Leg color="#2563eb" label="Defender"/>
            <Leg color="#9ca3af" label="Neutral"/>
            <Leg color="#eab308" label="Injection" border/>
            <Leg color="#16a34a" label="Propagation" border/>
            <Leg color="#f97316" label="Conflict" border/>
          </div>
          <div style={{fontSize:11, color:"#64748b", marginTop:8}}>
            Dashed circle = outside attacker's visibility radius r={VISIBILITY_R} (fog of war).
          </div>
        </div>
      </div>
    </div>
  );
}

/* ---------- Sub-components ---------- */
interface BeliefRowProps {
  id: string;
  value: number;
  hist: number[];
  onClick: () => void;
  selected: boolean;
}
function BeliefRow({ id, value, hist, onClick, selected }: BeliefRowProps) {
  const pct = value * 100;
  return (
    <div onClick={onClick} style={{
      display:"flex", alignItems:"center", gap:10,
      background: selected ? "#1e2a4a" : "#0f172a",
      borderRadius:8, padding:"8px 10px", cursor:"pointer",
      border: selected ? "1px solid #818cf8" : "1px solid transparent"
    }}>
      <span style={{fontWeight:700, fontSize:12, width:32}}>{id}</span>
      <div style={{flex:1, height:5, background:"#334155", borderRadius:3, overflow:"hidden"}}>
        <div style={{
          width:`${pct}%`, height:"100%",
          background: pct < 40 ? "#dc2626" : pct > 60 ? "#2563eb" : "#a78bfa",
          transition:"width .4s"
        }}/>
      </div>
      <Sparkline values={hist}/>
      <span style={{fontWeight:600, fontSize:11, width:34, textAlign:"right", color:"#cbd5e1"}}>
        {value.toFixed(2)}
      </span>
    </div>
  );
}

function Sparkline({ values }: { values: number[] }) {
  const w = 50, h = 18;
  if (!values || values.length === 0) return <svg width={w} height={h}/>;
  const pts = values.map((v,i) => {
    const x = values.length===1 ? w/2 : (i/(values.length-1))*w;
    const y = h - v*h;
    return `${x},${y}`;
  }).join(" ");
  return (
    <svg width={w} height={h} style={{flexShrink:0}}>
      <polyline points={pts} fill="none" stroke="#a78bfa" strokeWidth={1.5}/>
      {values.length === 1 && <circle cx={w/2} cy={h - values[0]*h} r={1.5} fill="#a78bfa"/>}
    </svg>
  );
}

function Leg({ color, label, border }: { color: string; label: string; border?: boolean }) {
  return (
    <div style={{display:"flex", alignItems:"center", gap:6}}>
      <span style={{
        width:12, height:12, borderRadius:"50%",
        background: border ? "transparent" : color,
        border: border ? `2.5px solid ${color}` : "none",
      }}/>
      <span style={{color:"#94a3b8"}}>{label}</span>
    </div>
  );
}

/* ---------- Styles ---------- */
const S: Record<string, CSSProperties> = {
  root: {
    display:"flex", height:"100vh", minHeight:600,
    fontFamily:"'DM Sans','Segoe UI',system-ui,sans-serif",
    background:"#0f172a", color:"#e2e8f0",
  },
  left: {
    flex:1, minWidth:0, position:"relative", overflow:"hidden",
    background:"radial-gradient(ellipse at center, #1e293b 0%, #0f172a 75%)",
    display:"flex", alignItems:"center", justifyContent:"center",
  },
  gridBg: {
    position:"absolute", inset:0,
    backgroundImage:
      "linear-gradient(rgba(148,163,184,0.04) 1px, transparent 1px), " +
      "linear-gradient(90deg, rgba(148,163,184,0.04) 1px, transparent 1px)",
    backgroundSize:"40px 40px",
  },
  svg: { width:"95%", maxWidth:900, height:"auto", position:"relative", zIndex:1 },
  bottomBar: {
    position:"absolute", bottom:14, left:14, right:14, zIndex:2,
    display:"flex", gap:18, fontSize:13,
    background:"rgba(15,23,42,0.85)", padding:"10px 16px",
    borderRadius:10, border:"1px solid #334155",
    backdropFilter:"blur(6px)",
  },
  right: {
    width:360, minWidth:320, padding:"22px 20px",
    background:"#1e293b", borderLeft:"1px solid #334155",
    display:"flex", flexDirection:"column", gap:14, overflowY:"auto",
  },
  title: {
    margin:0, fontSize:22, fontWeight:800, letterSpacing:"-0.02em",
    background:"linear-gradient(135deg, #f472b6, #818cf8)",
    WebkitBackgroundClip:"text", WebkitTextFillColor:"transparent",
  },
  subtitle: { margin:"3px 0 0", fontSize:11, color:"#64748b" },
  card: { background:"#0f172a", borderRadius:10, padding:"12px 14px" },
  sectionTitle: {
    fontSize:11, fontWeight:700, color:"#94a3b8",
    textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:6,
  },
  btnPrimary: {
    flex:1, padding:"9px 0", border:"none", borderRadius:8,
    background:"linear-gradient(135deg, #7c3aed, #6366f1)",
    color:"#fff", fontSize:13, fontWeight:700, cursor:"pointer",
  },
  btnSecondary: {
    padding:"9px 14px", border:"1px solid #334155", borderRadius:8,
    background:"transparent", color:"#cbd5e1", fontSize:13,
    fontWeight:600, cursor:"pointer",
  },
  tab: {
    flex:1, padding:"6px 8px", border:"1px solid #334155", borderRadius:6,
    background:"transparent", color:"#94a3b8", fontSize:11,
    fontWeight:600, cursor:"pointer",
  },
  tabActive: {
    flex:1, padding:"6px 8px", border:"1px solid #818cf8", borderRadius:6,
    background:"rgba(129,140,248,0.15)", color:"#e0e7ff", fontSize:11,
    fontWeight:700, cursor:"pointer",
  },
};