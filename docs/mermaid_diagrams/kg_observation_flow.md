# Knowledge and observations (schema v4)

```mermaid
flowchart TD
    Template[Immutable world template] --> Reset[Episode reset]
    Seed[Run seed + template fingerprint] --> Prior[Nested initial tile prior]
    Reset --> World[Live environment]
    Prior --> Memory[KnowledgeState remembered tiles]
    World --> Sense[Local sensing / scout / direct actions]
    Sense --> Memory
    Memory --> Representation[Layered-grid or tile-graph representation]
    Representation --> Graph[GraphSnapshot: local IDs and named metadata]
    Graph --> Annotate[Task and signed geometry annotations]
    World --> Vision[Compact semantic tile window]
    Annotate --> Pad[Padded observations + node/edge counts]
    Vision --> Pad
    Pad --> Compact[Compact per-sample graph batch]
    Compact --> Encoder[GAT or GINE with player-attention readout]
```

Completeness affects initial knowledge only. Sensing controls visual discovery independently.
Unseen changes never refresh memory. Episode reset restores the pristine world and prior.
The player is separate from underlying entities and encoded exclusively by its feature encoder.
