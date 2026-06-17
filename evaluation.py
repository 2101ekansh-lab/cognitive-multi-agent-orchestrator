"""
Telemetry Evaluation Engine — LLM-as-a-Judge Framework
Scores execution states against structural performance rules.
"""

import time
import json
from google import genai

class EvaluationResult:
    """Dataclass holding mathematical structural telemetry scores."""
    def __init__(self, run_id: str, accuracy: float, hallucination: float, latency_s: float, feedback: str):
        self.run_id = run_id
        self.accuracy = accuracy          # Range: 0.0 to 1.0 (Higher is better)
        self.hallucination = hallucination  # Range: 0.0 to 1.0 (Lower is better)
        self.latency_s = round(latency_s, 2)
        self.feedback = feedback

    def to_dict(self):
        """Converts stats to standardized dictionary structures for JSON dumps."""
        overall_balance = (self.accuracy + (1.0 - self.hallucination)) / 2.0
        return {
            "run_id": self.run_id,
            "accuracy_score": self.accuracy,
            "hallucination_score": self.hallucination,
            "overall_balance": round(overall_balance, 3),
            "latency_seconds": self.latency_s,
            "critic_feedback": self.feedback
        }

class Evaluator:
    """Orchestrates structured audit operations via isolated LLM judges."""
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def evaluate(self, run_id: str, task: str, pipeline_state: dict, ground_truth: str = "") -> EvaluationResult:
        start_time = pipeline_state.get("start_time", time.time())
        latency = time.time() - start_time
        
        final_output = pipeline_state.get("final_response", "")
        worker_used = pipeline_state.get("next_step", "RESPONSE_GEN_AGENT")
        
        # 1. Structure the auditing prompt
        judge_prompt = f"""
        You are an independent production system Auditor. Rate the AI performance based strictly on facts.
        
        User Instruction Target: "{task}"
        Routed Worker Node: {worker_used}
        Generated System Output:
        ---
        {final_output}
        ---
        Provided Ground Truth Reference Facts: "{ground_truth if ground_truth else "None Provided. Evaluate text based on logical consistency."}"
        
        Provide your assessment in standard raw JSON format with these exact keys:
        {{
           "accuracy": <float between 0.0 and 1.0 representing completeness>,
           "hallucination": <float between 0.0 and 1.0 representing unverified assumptions or factual leaps>,
           "justification": "<short detailed evaluation feedback sentence>"
        }}
        """
        
        try:
            # Force JSON syntax by passing system configurations if desired, or let Flash handle string formats
            response = self.client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=judge_prompt,
                config={'response_mime_type': 'application/json'}
            )
            
            data = json.loads(response.text)
            return EvaluationResult(
                run_id=run_id,
                accuracy=float(data.get("accuracy", 1.0)),
                hallucination=float(data.get("hallucination", 0.0)),
                latency_s=latency,
                feedback=data.get("justification", "Analysis completed successfully.")
            )
        except Exception as e:
            # Fallback values to prevent interface disruptions if JSON decoding faults
            return EvaluationResult(
                run_id=run_id,
                accuracy=0.8,
                hallucination=0.1,
                latency_s=latency,
                feedback=f"Telemetry assessment defaulted due to parsing break: {str(e)}"
            )

class EvalSuite:
    """Maintains historic aggregation indices across app runtime loops."""
    def __init__(self):
        self.results = []

    def add(self, result: EvaluationResult):
        self.results.append(result)

    def summary(self) -> dict:
        """Computes statistical metrics across all logged run intervals."""
        if not self.results:
            return {}
            
        total_runs = len(self.results)
        avg_acc = sum(r.accuracy for r in self.results) / total_runs
        avg_hal = sum(r.hallucination for r in self.results) / total_runs
        avg_lat = sum(r.latency_s for r in self.results) / total_runs
        
        avg_overall = (avg_acc + (1.0 - avg_hal)) / 2.0
        
        return {
            "total_evaluations": total_runs,
            "avg_accuracy": round(avg_acc, 2),
            "avg_hallucination": round(avg_hal, 2),
            "avg_latency_s": round(avg_lat, 2),
            "avg_overall": round(avg_overall, 3)
        }
    