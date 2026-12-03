# PII-RM Agent
**Offline CPU-Driven PII Pseudo-Anonymization Engine & Local Encrypted Vault**

[![Theoretical Architecture](https://img.shields.io/badge/Base_Architecture-QATNN--HFP-blue)](https://github.com/eDurphy/QATNN-HFP)
[![Execution](https://img.shields.io/badge/Execution-100%25_Local_CPU-green)](#architecture--data-flow)
[![Stack](https://img.shields.io/badge/Stack-ANSI_C_%2B_.NET_8-purple)](#tech-stack)
[![Encryption](https://img.shields.io/badge/Crypto-PBKDF2_%2B_AES--256--GCM-orange)](#security--encryption-model)

**PII-RM Agent** is an offline, local-first CLI/desktop tool designed to strip Personally Identifiable Information (PII) from native European CVs (Europass and custom layouts) without sending a single byte over the network.

Built as an applied text-only derivative of **[QATNN-HFP](https://github.com/eDurphy/QATNN-HFP)** (*Quantized Adaptive Trainer Neural Network – Hybrid Fixed-Point*), it combines deterministic regular expressions with a pure-C ternary neural NER model (`RWKV-6` + `SiLUNS`) to generate clean, zero-metadata pseudo-anonymous PDFs tagged with a random candidate ID, while keeping the encrypted entity mapping strictly isolated on the HR workstation.

---

## Key Features

* **100% Offline & Zero External APIs:** All parsing, neural inference, PDF generation, and cryptographic operations execute locally on standard consumer CPUs without GPU dependencies.
* **Hybrid Detection Pipeline (Regex + QATNN-HFP):**
  * **Deterministic Regex:** Captures structured identifiers (`email`, `phone`, `URL`, `IBAN`, Italian `Codice Fiscale`).
  * **Contextual Ternary NER (`QATNN-HFP` in C):** Identifies unstructured PII (`first/last name`, `street address`, `date of birth`, `online handles`) while filtering false positives (e.g., institutions containing proper names such as *"Politecnico di Milano"* or *"Università Luigi Bocconi"*).
* **Consistent Placeholder Substitution:** Replaces detected entities with numbered placeholders (`[NOME_1]`, `[EMAIL_1]`, `[INDIRIZZO_1]`, etc.) across the entire document without altering skills, job titles, dates, or educational qualifications.
* **Clean Output PDF (Zero Leakage):** Generates a brand-new text-only PDF from scratch containing only the anonymized text and a unique random candidate ID (e.g., `ID: 7F3A`), stripping all embedded photos, images, and PDF metadata.
* **Zero-Knowledge Local Vault & `Decrypter`:** Stores the `Candidate ID -> Original PII` mapping exclusively inside a local encrypted vault on the HR machine—never inside the exported PDF. Authorized operators can restore original values via the built-in **Decrypter** module using the candidate ID and external passphrase.

---

## Architecture & Data Flow

```text
[HR WORKSTATION — 100% LOCAL OFFLINE EXECUTION]

  1. INPUT: Original CV (.pdf, native text)
        │
        ▼
  2. PARSING: Structured text extraction (images & metadata discarded)
        │
        ▼
  3. HYBRID DETECTION: Deterministic Regex + QATNN-HFP Engine (ANSI C)
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
  4a. CLEAN OUTPUT PDF               4b. LOCAL ENCRYPTED VAULT
  • Anonymized text + labels         • Mapping: ID_7F3A -> { [NOME_1]: ... }
  • Candidate ID header (e.g. 7F3A)  • KDF: PBKDF2-HMAC-SHA256 (>= 600k iter.)
  • Zero images, zero metadata       • Cipher: AES-256-GCM (.NET stdlib)
        │                                  │
        ▼                                  ▼
  Safe Export to Screening / HR      5. DECRYPTER MODULE (CLI)
                                     Candidate ID + Vault + Passphrase -> Clear Text
```

---

## Neural Engine Specification (`QATNN-HFP`)

PII-RM Agent runs a domain-specific, text-only instance of **[QATNN-HFP](https://github.com/eDurphy/QATNN-HFP)**:

| Parameter | Specification |
| :--- | :--- |
| **Backbone** | Linear recurrence **RWKV-6 (Finch)** + Pre-Norm + SwiGLU |
| **Quantization Regime** | Ternary active weights `{-1, 0, +1}` (**1.625-bit** block-packed) |
| **Arithmetic Contract** | Hybrid Fixed-Point (`Q16.15`, `Q4.11`, `UQ0.16`, `UQ4.12`); FP32 confined strictly to `RMSNorm`, recurrent state, and terminal loss |
| **Activation** | **SiLUNS** (division-free piecewise bit-shift SiLU approximation in `Q16.15`) |
| **Tokenizer** | Byte-level BPE (`V = 1024`: 256 base bytes + 768 merges) |
| **Runtime** | Pure **ANSI C / C99** native core invoked by **.NET (C#)** |
| **Training Corpus** | **100% synthetic CV dataset** (zero real personal CVs used) with hard-negative institution names |
| **Evaluation Target** | **Recall $\ge 95\%$** (prioritizing zero leaked PII) and **Precision $\ge 85\%$** |

---

## Security & Encryption Model

* **Separation of Data & Ciphertext:** The exported PDF never embeds encrypted payloads or metadata. Even if an anonymized CV is shared externally, there is no ciphertext attached to brute-force offline.
* **Standard .NET Cryptography (No Custom Primitives):**
  * **Key Derivation:** `PBKDF2-HMAC-SHA256` (`System.Security.Cryptography.Rfc2898DeriveBytes`, $\ge 600,000$ iterations + random 128/256-bit Salt) or `Argon2id`.
  * **Authenticated Encryption:** `AES-256-GCM` (`System.Security.Cryptography.AesGcm`) with a unique random 96-bit Nonce and 128-bit authentication tag.
* **Passphrase Policy:** Passphrases are never stored or logged. If the passphrase is lost, the vault entry cannot be recovered and the original CV must be re-processed.

---

## CLI Workflow (MVP)

```bash
# 1. Anonymize a CV and store the encrypted mapping in the local vault
piirm anonymize --input ./cv_candidato.pdf --out-dir ./output --vault ./hr_vault.bin

# Output:
# [OK] Generated clean PDF: ./output/CV_7F3A_anon.pdf (Candidate ID: 7F3A)
# [OK] Encrypted mapping saved to ./hr_vault.bin (AES-256-GCM)

# 2. Restore original PII values from the local vault using Candidate ID + Passphrase
piirm decrypt --id 7F3A --vault ./hr_vault.bin

# 3. Evaluate Precision / Recall / F1 on the synthetic benchmark dataset
piirm eval --dataset ./data/synthetic_test.jsonl --model ./weights/qatnn_pii.bin
```

---

## Repository Structure

```text
PII-RM-Agent/
├── engine/                 # Pure ANSI C / C99 QATNN-HFP inference & training core
├── src/                    # .NET (C#) CLI, PDF parser/builder, Regex & AES-256-GCM vault
├── dataset-gen/            # 100% synthetic Europass CV & hard-negative generator
├── docs/                   # Project plan & technical documentation
├── LICENSE
└── README.md
```

---

## Tech Stack

* **Inference & Training Engine:** C (C99) — multiplier-free integer matrix traversal
* **Orchestrator, PDF Pipeline & Crypto:** .NET 8 / C# (`AesGcm`, `Rfc2898DeriveBytes`)
* **Related Theoretical Repository:** [eDurphy/QATNN-HFP](https://github.com/eDurphy/QATNN-HFP)

---

## Project Governance & Authors

* **Otello Zilli** — Project Management, `QATNN-HFP` C Engine, PDF Parsing & Cryptography
* **Fabian Shkina** — System Design, Synthetic Dataset Generation, Output Pipeline & `Decrypter` CLI/UI

---

## License

This project is released under the terms specified in the [LICENSE](LICENSE) file.
