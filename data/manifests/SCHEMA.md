# Manifest schema

Preferred format: **CSV** (`mini_manifest.csv`) or **JSONL** (one object per line).

## Fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `item_id` | string | yes | Stable ID for the physical item (same across its photos) |
| `image_path` | string | yes | Path relative to project root (e.g. `data/gallery/item001_a.jpg`) |
| `split` | string | yes | `gallery` \| `val` \| `test` |
| `role` | string | yes | `labeled` \| `distractor` \| `hard` |
| `hard_group` | string | no | e.g. `black_bottle`, `keys`, `earbuds_case`, `backpack`; empty if N/A |
| `text` | string | no | Public caption / description |
| `category` | string | no | Coarse category (bottle, keys, …) |
| `location` | string | no | Optional metadata (post-retrieve ablation only) |
| `date` | string | no | Optional ISO date |
| `source` | string | no | Provenance note (e.g. `synthetic`, `wikimedia_commons`, `openverse:…`) |
| `source_url` | string | no | Public page / file URL for scraped images |
| `license` | string | no | License short name when known (CC0, CC BY-SA, …) |
| `notes` | string | no | Free-form |

## Role semantics

- **labeled** — owned/collected item with known match pairs across photos of the same `item_id`
- **distractor** — non-match gallery filler (scraped posts or extras); expands N
- **hard** — labeled item that belongs to a visually similar hard group (also participates in match pairs)

## Matching rule

A query image matches a gallery row if and only if they share the same `item_id` and the gallery row is not the identical file. Distractors never match any query.

## Example CSV header

```csv
item_id,image_path,split,role,hard_group,text,category,location,date,source,source_url,license,notes
```
