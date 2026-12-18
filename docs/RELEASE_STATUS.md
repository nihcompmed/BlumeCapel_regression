# Release scope and remaining evidence

This reader repository contains selected numerical implementations, portable experiment entry points, 21 working figure commands, compact figure inputs, and frozen KF49 processed data. It excludes the internal task archive, duplicate plotting revisions, cluster launch files, logs, and large historical fit collections.

## What can be repeated here

- The 21 figure commands redraw supplied numerical summaries or identified display reconstructions.
- A1/A2, correlation-sweep, noise-sweep, and toy data-generation procedures are supplied with recorded settings.
- BC/VG and diagnostic workers, synthetic penalty-method workers, and current KF49 nonnegative cores are supplied.
- Objective checks, closed-form nonnegative-solver checks, and short archived-worker regression tests are included.

## What remains incomplete

- Complete original standardized inputs, realized splits, and feature dictionaries for every reported real dataset are not established in the available archive.
- Gasoline/Riboflavin and Ames/Concrete/Bike prediction figures use values recovered from archived vector figures. The amplitude-floor figure also uses finite-precision display values. These inputs do not substitute for original candidate/model records.
- The six correlation heatmaps retain archived pixels because numerical matrices and the Riboflavin ordering table were not recovered.
- Full diagnostic trajectory collections for the ablation, correlation, and noise studies were not found in the returned analysis bundles. Supplied summaries are not full fitted-state archives.
- Complete historical VG and dense-MCP candidate pools are not established for the primary A1/A2 selection reanalysis.
- Some original real-data dataset-specific penalty workflows and complete intermediate selections are not established. Available real-data workers are not a complete end-to-end reproduction of all five datasets.

The complete locally available archival records remain outside this reader repository in the author's prior release preparation. A separately organized public data deposit is still needed for large records promised in the manuscript. This packaging task did not create a public deposit or check remote availability.

## Selection qualifications

Preserved source documentation identifies nearest-target-K selection and test error as a validation-tie-break in some historical real-data workflows. It also identifies a test-error tie-break in the historical soft-hard diagnostic workflow. These choices have not been silently changed. A successful redraw does not establish agreement with an exact-K, validation-only protocol or establish that these differences have no numerical effect.

This repository can be used at its stated scope. It must not be represented as fulfilling every manuscript code, processed-data, candidate-pool, and fitted-state availability promise until missing material is recovered or the availability statements are narrowed.

## Attribution and provenance

`source_map.json` maps redistributed sources and inputs to original archive paths and hashes, with separate hashes for portable copies. Historical path strings in provenance records identify origins and are not installation requirements. Unchanged numerical modules remain byte-identical to their archived implementations.

KF49 nonnegative methods are project transcriptions, not software released by the cited authors. The earlier custom coordinate-descent MCP benchmark is not the current KF49 nonnegative MCP implementation. No project license has been chosen; see [license status](LICENSE_STATUS.md).
