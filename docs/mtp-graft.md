# Updating the Qwen4 MTP drafter

Use a single-file base pack and a compatible donor from the same model.
The base can already contain GPTQ experts installed with `--experts-from`.

```sh
python3 tools/convert/convert.py --sections-from base.basalt --mtp-from donor.basalt --out updated.basalt
```

For a multipart donor, pass the first part. To avoid downloading the entire
donor, pass a directory containing these three files from one pinned revision.

| File | Contents |
| --- | --- |
| `header.bin` | First 65,536 bytes of the first file |
| `mtp-dense.bin` | Complete `mtp/dense` section |
| `mtp-experts.bin` | Complete `mtp/experts` section |

Use the section offsets within their respective parts. Verify the header
against a trusted source. The converter checks the two payloads against
the supplied header and compares the declared sizes and hashes for the
tokenizer, expert layout and MTP dense index. These checks cannot establish
the donor's training lineage.

Both replacement sections must match their respective base sizes. The
output keeps the base's target weights, tokenizer and `mtp/draft_vocab`.
It records the donor size, first header SHA-256 and copied section names
in `checkpoint.mtp_from`, preserving prior expert provenance. A base that
already records `checkpoint.mtp_from` is refused. Keep the original base
for subsequent updates.

Allow space for a complete output pack. Use a fresh output name.
Without `--force`, publishing the MTP output requires hard-link support
in the destination directory.
