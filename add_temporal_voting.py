#!/usr/bin/env python3
"""Add a 3-window temporal majority vote to the Wi-Fi CSI simulation HTML.

Usage from the project root:
    python add_temporal_voting.py simulation/room_simulation_ai_fixed.html

Creates simulation/room_simulation_ai_stable.html and leaves the input untouched.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RENDER_BLOCK = r'''function renderAiPrediction(prediction,latencyMs){
 const probabilities=prediction.probabilities||{};
 const raw=String(prediction.raw_prediction||prediction.activity||'unknown').toLowerCase();
 const confidence=Number(prediction.confidence||0);
 const accepted=MODEL_CLASS_SET.has(raw)&&prediction.activity!=='uncertain'&&confidence>=0.60;

 // One vote per completed 200-frame CSI window. Low-confidence results occupy
 // a slot but do not vote for a class.
 state.ai.recentPredictions.push({
   label:accepted?raw:'uncertain',
   raw,
   confidence,
   probabilities
 });
 if(state.ai.recentPredictions.length>3)state.ai.recentPredictions.shift();

 const counts={};
 MODEL_CLASSES.forEach(name=>counts[name]=0);
 state.ai.recentPredictions.forEach(item=>{
   if(MODEL_CLASS_SET.has(item.label))counts[item.label]++;
 });
 const ranked=Object.entries(counts).sort((a,b)=>b[1]-a[1]);
 const [winner,votes]=ranked[0]||['',0];
 const hasConsensus=votes>=2;

 // Average probability bars over the recent windows to reduce visual noise.
 const averaged={};
 MODEL_CLASSES.forEach(name=>{
   const values=state.ai.recentPredictions.map(item=>Number(item.probabilities?.[name]||0));
   averaged[name]=values.length?values.reduce((sum,value)=>sum+value,0)/values.length:0;
 });

 const titleEl=$('aiActivity');
 if(hasConsensus){
   state.ai.stableActivity=winner;
   titleEl.textContent=winner.replaceAll('_',' ').toUpperCase();
   titleEl.style.color=ACTIVITY_COLORS[winner]||'var(--text)';
   const matching=state.ai.recentPredictions.filter(item=>item.label===winner);
   const consensusConfidence=matching.reduce((sum,item)=>sum+item.confidence,0)/matching.length;
   $('aiConfidenceBar').style.width=`${clamp(consensusConfidence*100,0,100)}%`;
   $('aiConfidenceBar').classList.toggle('danger',winner==='falling');
   $('aiConfidenceText').textContent=`Temporal consensus: ${votes}/3 windows · Mean confidence: ${(consensusConfidence*100).toFixed(2)}% · API: ${latencyMs.toFixed(0)} ms`;
   $('aiDescription').textContent=`${prediction.status||'CNN-LSTM activity prediction'} Latest raw result: ${raw.toUpperCase()} (${(confidence*100).toFixed(2)}%). Displayed class requires at least 2 of the last 3 windows to agree.`;
 }else{
   state.ai.stableActivity=null;
   titleEl.textContent='ANALYZING ACTIVITY';
   titleEl.style.color='var(--amber)';
   $('aiConfidenceBar').style.width=`${clamp(Math.max(...Object.values(averaged))*100,0,100)}%`;
   $('aiConfidenceBar').classList.remove('danger');
   $('aiConfidenceText').textContent=`Consensus pending: ${votes}/3 matching windows · Latest raw: ${raw.toUpperCase()} (${(confidence*100).toFixed(2)}%)`;
   $('aiDescription').textContent=`Recent predictions do not yet agree. Collected ${state.ai.recentPredictions.length}/3 windows; waiting for at least 2 matching predictions. Latest API latency: ${latencyMs.toFixed(0)} ms.`;
 }

 const ordered=MODEL_CLASSES.map(name=>[name,averaged[name]]).sort((a,b)=>b[1]-a[1]);
 $('aiProbabilityList').innerHTML=ordered.map(([name,value])=>{
   const pct=clamp(value*100,0,100);
   return `<div class="ai-prob"><span class="prob-name">${name}</span><div class="ai-prob-track"><div class="ai-prob-fill" style="width:${pct}%"></div></div><span class="prob-val">${pct.toFixed(1)}%</span></div>`;
 }).join('');

 // Preserve the latest raw result for the collection/progress UI and debugging.
 state.ai.lastResult=prediction;
}'''


def replace_once(pattern: str, replacement: str, source: str, label: str) -> str:
    updated, count = re.subn(pattern, lambda _match: replacement, source, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(f"Could not locate exactly one {label} block (matches: {count}). No output was written.")
    return updated


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python add_temporal_voting.py path/to/room_simulation_ai_fixed.html")
        return 2

    source_path = Path(sys.argv[1]).expanduser().resolve()
    if not source_path.is_file():
        print(f"ERROR: HTML file not found: {source_path}")
        print("Make sure you pass your existing room_simulation_ai_fixed.html file.")
        return 2

    html = source_path.read_text(encoding="utf-8")

    html = replace_once(
        r"function renderAiPrediction\(prediction,latencyMs\)\{.*?\n\}\nasync function sendAiWindow\(\)",
        RENDER_BLOCK + "\nasync function sendAiWindow()",
        html,
        "renderAiPrediction",
    )

    # Extend the AI state exactly once; fail safely if the file is a different version.
    html = replace_once(
        r"ai:\{connected:false,busy:false,abortController:null,amplitude:\[\],phase:\[\],samplesSinceRequest:0,totalRequests:0,lastRequestAt:0,lastResult:null,generation:0,lastProgressBucket:-1,lastUnsupportedMode:null\}",
        "ai:{connected:false,busy:false,abortController:null,amplitude:[],phase:[],samplesSinceRequest:0,totalRequests:0,lastRequestAt:0,lastResult:null,recentPredictions:[],stableActivity:null,generation:0,lastProgressBucket:-1,lastUnsupportedMode:null}",
        html,
        "AI state initialization",
    )

    # Reset the voting history whenever activity/settings change, so votes from
    # a previous selected simulation mode cannot affect the next one.
    html = replace_once(
        r"state\.ai\.lastResult=null;\n clearAiPredictionDisplay\(",
        "state.ai.lastResult=null;\n state.ai.recentPredictions=[];\n state.ai.stableActivity=null;\n clearAiPredictionDisplay(",
        html,
        "AI vote-history reset",
    )

    output_path = source_path.with_name("room_simulation_ai_stable.html")
    output_path.write_text(html, encoding="utf-8", newline="\n")
    print("SUCCESS: Temporal-voting HTML created.")
    print(f"Input : {source_path}")
    print(f"Output: {output_path}")
    print("Voting: at least 2 of the last 3 accepted model predictions must agree.")
    print("Original and input fixed HTML files were not changed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
