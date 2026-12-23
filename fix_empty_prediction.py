#!/usr/bin/env python3
"""Patch the Wi-Fi CSI room simulation so stale CNN-LSTM results are cleared.

Usage (from the project root):
    python fix_empty_prediction.py simulation/room_simulation.html

The script writes simulation/room_simulation_ai_fixed.html and leaves the
original HTML untouched. It uses only Python's standard library.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RESET_BLOCK = r'''function clearAiPredictionDisplay(title='Waiting for CSI window', detail='A fresh 200-frame CSI window is required for the next prediction.'){
 $('aiActivity').textContent=title;
 $('aiActivity').style.color='var(--text)';
 $('aiConfidenceBar').style.width='0%';
 $('aiConfidenceBar').classList.remove('danger');
 $('aiConfidenceText').textContent='Model confidence: --';
 $('aiProbabilityList').innerHTML='';
 if(detail)$('aiDescription').textContent=detail;
}
function resetAiWindow(reason){
 // Invalidate and cancel any request made for the previous activity/settings.
 state.ai.generation++;
 if(state.ai.abortController){
   state.ai.abortController.abort();
   state.ai.abortController=null;
 }
 state.ai.busy=false;
 state.ai.amplitude=[];
 state.ai.phase=[];
 state.ai.samplesSinceRequest=0;
 state.ai.lastProgressBucket=-1;
 state.ai.lastUnsupportedMode=null;
 // Never leave a previous class (for example ENTERING) visible for a new mode.
 state.ai.lastResult=null;
 clearAiPredictionDisplay('Waiting for CSI window',reason||'Collecting a fresh 200-frame CSI window.');
}'''

SEND_BLOCK = r'''async function sendAiWindow(){
 if(state.ai.busy||state.ai.amplitude.length<AI_WINDOW_SIZE)return;
 if(state.subcarriers!==30){
   setAiMessage('Select 30 subcarriers',`The trained model expects exactly 30 subcarriers. Current setting: ${state.subcarriers}.`);
   return;
 }
 if(!MODEL_CLASS_SET.has(state.mode)){
   clearAiPredictionDisplay('Activity not supported by model',`${ACTIVITIES[state.mode].title} is a simulation-only activity. The trained model supports: ${MODEL_CLASSES.join(', ')}.`);
   return;
 }
 const amplitude=state.ai.amplitude.slice(-AI_WINDOW_SIZE);
 const phase=state.ai.phase.slice(-AI_WINDOW_SIZE);
 if(amplitude.some(row=>row.length!==30)||phase.some(row=>row.length!==30)){
   setAiMessage('CSI window shape error','Each CSI frame must contain 30 amplitude and 30 phase values.');
   return;
 }
 const requestGeneration=state.ai.generation;
 const controller=new AbortController();
 state.ai.abortController=controller;
 state.ai.busy=true;
 const started=performance.now();
 setAiMessage(`Running CNN-LSTM for ${state.mode.toUpperCase()}…`,'Sending one fresh 200-frame simulated CSI window to the local Flask prediction API.');
 try{
   if(!state.ai.connected){
     const online=await checkAiServer(false);
     if(!online)throw new Error('Server unavailable. Start python model/prediction_server.py, then click Check server.');
   }
   // The selected activity may have changed while the health check was running.
   if(requestGeneration!==state.ai.generation)return;
   const response=await fetch(`${AI_API_URL}/predict`,{
     method:'POST',
     headers:{'Content-Type':'application/json'},
     body:JSON.stringify({amplitude,phase}),
     signal:controller.signal
   });
   const body=await response.json();
   if(!response.ok||body.success!==true)throw new Error(body.error||`HTTP ${response.status}`);
   // Never let a delayed response overwrite the current activity's UI.
   if(requestGeneration!==state.ai.generation)return;
   const elapsed=performance.now()-started;
   renderAiPrediction(body.prediction,elapsed);
   state.ai.totalRequests++;
   log(`CNN-LSTM API prediction: ${body.prediction.activity} (${(body.prediction.confidence*100).toFixed(1)}%)`);
 }catch(error){
   if(requestGeneration===state.ai.generation&&error.name!=='AbortError'){
     $('aiDescription').textContent=error.message;
     if(!state.ai.lastResult)$('aiActivity').textContent='Prediction request failed';
     log(`AI API error: ${error.message}`,true);
   }
 }finally{
   // An older/aborted request must not reset a newer request's state.
   if(requestGeneration===state.ai.generation){
     state.ai.busy=false;
     state.ai.abortController=null;
     state.ai.lastRequestAt=performance.now();
     state.ai.samplesSinceRequest=0;
     state.ai.lastProgressBucket=-1;
   }
 }
}'''


def replace_once(pattern: str, replacement: str, source: str, label: str) -> str:
    updated, count = re.subn(pattern, lambda _m: replacement, source, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(f"Could not locate exactly one {label} block (matches: {count}). No output was written.")
    return updated


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python fix_empty_prediction.py path/to/room_simulation.html')
        return 2

    source_path = Path(sys.argv[1]).expanduser().resolve()
    if not source_path.is_file():
        print(f'ERROR: HTML file not found: {source_path}')
        return 2

    html = source_path.read_text(encoding='utf-8')

    # Add a proper reset/clear routine, preserving the following health-check function.
    html = replace_once(
        r'function resetAiWindow\(reason\)\{.*?\n\}\nasync function checkAiServer',
        RESET_BLOCK + '\nasync function checkAiServer',
        html,
        'resetAiWindow',
    )

    # Replace the inference request routine, preserving collectAiSample below it.
    html = replace_once(
        r'async function sendAiWindow\(\)\{.*?\n\}\nfunction collectAiSample\(\)\{',
        SEND_BLOCK + '\nfunction collectAiSample(){',
        html,
        'sendAiWindow',
    )

    # Make the collection state name the selected class (for example, EMPTY).
    html = replace_once(
        r"setAiMessage\('Collecting new CSI window',`Collecting 200 frames for \${mode}\.`\);",
        r"setAiMessage(`Collecting ${mode.toUpperCase()} CSI…`,`Collecting 200 fresh frames for ${ACTIVITIES[mode].title}.`);",
        html,
        'supported-mode collection message',
    )

    # Keep the page's AI state explicit (the reset helper also works if this
    # property was absent, but initializing it makes the lifecycle clearer).
    html = replace_once(
        r"ai:\{connected:false,busy:false,amplitude:\[\],phase:\[\],samplesSinceRequest:0,totalRequests:0,lastRequestAt:0,lastResult:null,generation:0,lastProgressBucket:-1,lastUnsupportedMode:null\}",
        "ai:{connected:false,busy:false,abortController:null,amplitude:[],phase:[],samplesSinceRequest:0,totalRequests:0,lastRequestAt:0,lastResult:null,generation:0,lastProgressBucket:-1,lastUnsupportedMode:null}",
        html,
        'AI state initialization',
    )

    output_path = source_path.with_name('room_simulation_ai_fixed.html')
    output_path.write_text(html, encoding='utf-8', newline='\n')

    print('SUCCESS: Updated complete HTML file created.')
    print(f'Input : {source_path}')
    print(f'Output: {output_path}')
    print('Original file was not changed.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, RuntimeError) as exc:
        print(f'ERROR: {exc}')
        raise SystemExit(1)
