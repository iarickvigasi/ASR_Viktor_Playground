from typing import List, Tuple, Dict, Any
import jiwer
from dataclasses import dataclass


@dataclass
class WERResult:
    wer: float
    mer: float
    wil: float
    wip: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_length: int
    hypothesis_length: int
    reference: str
    hypothesis: str
    
    @property
    def accuracy(self) -> float:
        return max(0.0, 1.0 - self.wer)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "wer": self.wer,
            "mer": self.mer,
            "wil": self.wil,
            "wip": self.wip,
            "accuracy": self.accuracy,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "hits": self.hits,
            "reference_length": self.reference_length,
            "hypothesis_length": self.hypothesis_length,
        }


class WERCalculator:
    
    def __init__(self, normalize: bool = True, words_to_filter: List[str] = None):
        self.normalize = normalize
        self.words_to_filter = words_to_filter or []
        
        self.transformation = self._build_transformation()
    
    def _build_transformation(self) -> jiwer.Compose:
        transformations = []
        
        if self.normalize:
            transformations.extend([
                jiwer.ToLowerCase(),
                jiwer.RemoveMultipleSpaces(),
                jiwer.Strip(),
                jiwer.RemovePunctuation(),
                jiwer.RemoveEmptyStrings()
            ])
        
        if self.words_to_filter:
            transformations.append(
                jiwer.RemoveSpecificWords(self.words_to_filter)
            )
        
        return jiwer.Compose(transformations) if transformations else None
    
    def calculate(self, reference: str, hypothesis: str) -> WERResult:
        if not reference:
            return WERResult(
                wer=1.0 if hypothesis else 0.0,
                mer=1.0 if hypothesis else 0.0,
                wil=1.0 if hypothesis else 0.0,
                wip=0.0,
                substitutions=0,
                deletions=0,
                insertions=len(hypothesis.split()) if hypothesis else 0,
                hits=0,
                reference_length=0,
                hypothesis_length=len(hypothesis.split()) if hypothesis else 0,
                reference=reference,
                hypothesis=hypothesis
            )
        
        if not hypothesis:
            ref_length = len(reference.split())
            return WERResult(
                wer=1.0,
                mer=1.0,
                wil=1.0,
                wip=0.0,
                substitutions=0,
                deletions=ref_length,
                insertions=0,
                hits=0,
                reference_length=ref_length,
                hypothesis_length=0,
                reference=reference,
                hypothesis=hypothesis
            )
        
        measures = jiwer.compute_measures(
            reference,
            hypothesis,
            truth_transform=self.transformation,
            hypothesis_transform=self.transformation
        )
        
        return WERResult(
            wer=measures['wer'],
            mer=measures['mer'],
            wil=measures['wil'],
            wip=measures['wip'],
            substitutions=measures['substitutions'],
            deletions=measures['deletions'],
            insertions=measures['insertions'],
            hits=measures['hits'],
            reference_length=len(measures['truth'].split()),
            hypothesis_length=len(measures['hypothesis'].split()),
            reference=reference,
            hypothesis=hypothesis
        )
    
    def calculate_batch(
        self, 
        references: List[str], 
        hypotheses: List[str]
    ) -> Tuple[WERResult, List[WERResult]]:
        
        if len(references) != len(hypotheses):
            raise ValueError("References and hypotheses must have the same length")
        
        individual_results = []
        for ref, hyp in zip(references, hypotheses):
            individual_results.append(self.calculate(ref, hyp))
        
        if not references:
            return WERResult(
                wer=0.0, mer=0.0, wil=0.0, wip=0.0,
                substitutions=0, deletions=0, insertions=0, hits=0,
                reference_length=0, hypothesis_length=0,
                reference="", hypothesis=""
            ), individual_results
        
        aggregate_measures = jiwer.compute_measures(
            references,
            hypotheses,
            truth_transform=self.transformation,
            hypothesis_transform=self.transformation
        )
        
        aggregate_result = WERResult(
            wer=aggregate_measures['wer'],
            mer=aggregate_measures['mer'],
            wil=aggregate_measures['wil'],
            wip=aggregate_measures['wip'],
            substitutions=aggregate_measures['substitutions'],
            deletions=aggregate_measures['deletions'],
            insertions=aggregate_measures['insertions'],
            hits=aggregate_measures['hits'],
            reference_length=sum(len(ref.split()) for ref in references),
            hypothesis_length=sum(len(hyp.split()) for hyp in hypotheses),
            reference=" | ".join(references),
            hypothesis=" | ".join(hypotheses)
        )
        
        return aggregate_result, individual_results