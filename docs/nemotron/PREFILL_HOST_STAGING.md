# Nemotron Prefill host staging

When the full page-locked expert arena cannot be allocated, the engine reads expert weights from the file mapping.
`STRATA_NEMO_MMAP_EXPERTS=1` chooses that mapping explicitly instead of allocating the full arena. This is opt-in;
the normal arena allocation and its existing fallback are unchanged by default.

For the file-mapped path, `STRATA_NEMO_PREFILL_HOST_WORKERS=N` enables a bounded CPU worker pool for the prompt expert
queue when `N` is positive. It is disabled by default. `STRATA_NEMO_PREFILL_HOST_SLOTS=N` chooses the number of pinned
host buffers, default 16. The engine prints the workers, slot count and total locked memory when the path is active.
The worker pool is not used when the full expert arena is already page-locked.

Each selected expert's two mapped weight slices are copied into a host slot, then submitted as one H2D copy. CPU workers fill slots concurrently. The queue's original ordering, skipped items and GPU ring reader events are preserved. A host slot is reused only after its previous H2D completion event; a GPU ring slot is reused only after its previous reader event. This path does not change the router or Decode/MTP staging.

Worker counts are limited to 32 and slots to 64. The pinned footprint is the slot count times the largest expert blob.
Pinned pages consume host RAM and do not keep the mapped source file resident. This does not eliminate disk reads when
the file's pages are evicted. The optimal worker count depends on CPU, RAM, storage and the workload; measure it on the
deployment system. This option can consume more CPU and is not a measured improvement for the page-locked arena.
