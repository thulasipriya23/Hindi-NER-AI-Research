# Hindi NER Error Analysis Report

**Project:** Hindi Named Entity Recognition (NER) on Naamapadam (`ai4bharat/naamapadam`, `hi`)
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
**Evaluation Methodology:** `src/evaluate_ner.py` (strict occurrence-aware entity-level matching)
**Source of Examples Below:** First `1,064` validation prediction records (`index: 0` through `1063`, provided from the ongoing 10K validation inference export).
**Status:** **`36` genuine categorized error examples populated** across all 6 required categories. Full-file aggregate counts (`PER`/`ORG`/`LOC` confusion matrix, total FP/FN sub-type counts, and invalid JSON %) are **`PENDING`** until the complete validation/test JSONL file is scored locally with `python -m src.error_analysis`.

---

## 1. Objective and Evaluation Methodology

1. **Input Alignment:** Prediction records (`{"index": ..., "tokens": [...], "target": "...", "prediction": "..."}`) are checked for record count and exact `tokens` alignment.
2. **Strict JSON Schema Validation (`parse_entities_json`):** A prediction is valid only if it parses as a JSON object (`dict`) with an `"entities"` list of objects containing a non-empty string `"text"` and `"type"` in `{"PER", "ORG", "LOC"}`. Invalid or truncated JSON predictions are scored as `[]`.
3. **Occurrence-Aware Exact Matching (`src/evaluate_ner.py`):** Per-sentence `(text, type)` tuples are matched via `collections.Counter` multisets (`pred & gold` → `TP`, `pred - gold` → `FP`, `gold - pred` → `FN`). No partial credit is given for boundary differences, type mismatches, or extra occurrences.

---

## 2. Aggregate Metrics Reference

| Tag | Zero-Shot Baseline (`test`, n=867)* | 20K QLoRA (`test`, n=867)** | 10K QLoRA (`validation`, full file) |
|---|---:|---:|---:|
| `PER` | TP `46` / FP `145` / FN `731` / F1 `9.50%` | TP `520` / FP `125` / FN `257` / F1 `73.14%` | `PENDING` |
| `ORG` | TP `37` / FP `113` / FN `470` / F1 `11.26%` | TP `304` / FP `288` / FN `203` / F1 `55.32%` | `PENDING` |
| `LOC` | TP `20` / FP `112` / FN `580` / F1 `5.46%` | TP `446` / FP `284` / FN `154` / F1 `67.07%` | `PENDING` |
| **Overall Micro** | TP `103` / FP `370` / FN `1,781` / F1 `8.74%` | TP `1,270` / FP `697` / FN `614` / F1 `65.96%` | `PENDING` |
| **Invalid JSON** | `692 / 867` (`79.82%`) | `6 / 867` (`0.69%`) | `PENDING` |

*\*From `outputs/baseline/baseline_evaluation.json`. \*\*Historical run recorded in `reports/QLORA_20000_EVALUATION.md` (raw predictions not archived locally).*

---

## 3. Summary of the 36 Categorized Examples Below

| Category | Examples Included Below | Full-File Count | Primary Root Cause & Proposed Fix |
|---|---:|---:|---|
| **Invalid JSON (Truncated Output)** | `6` | `PENDING` | Output hit `max_new_tokens` on long multi-entity sentences. **Fix:** Increase `max_new_tokens` (e.g., `512`–`768`) during inference and add constrained JSON decoding. |
| **Gold-Label Noise (Machine-Projected)** | `8` | `PENDING` | Noisy projected `target` annotations (postpositions, conjunctions, pronouns tagged as entities, or missed entities). **Fix:** Hand-label 100 validation sentences to measure noise rate and filter/re-weight noisy training spans. |
| **Wrong Entity Type** | `6` | `PENDING` | Exact span text matched gold, but `PER`/`ORG`/`LOC` differed (e.g., institutions/places/titles). **Fix:** Add targeted `ORG`-vs-`LOC` and `PER`-vs-`ORG` context examples and clean projected labels. |
| **Boundary Error** | `6` | `PENDING` | Partial span truncation, extra honorifics (`श्री`), or splitting hyphenated/multi-word names. **Fix:** Standardize annotation guidelines on honorifics/hyphenated spans and ensure consistent BIO→JSON conversion. |
| **Missed Entity (False Negative)** | `5` | `PENDING` | Valid JSON output omitted a gold entity. **Fix:** Train on more clean Hindi examples and inspect class-balanced sampling for rare/foreign names. |
| **False Positive (Spurious Entity)** | `5` | `PENDING` | Model tagged a common noun, verb, adjective, or non-entity phrase as an entity. **Fix:** Increase hard-negative (all-`O` and common-noun) examples in fine-tuning data and calibrate prompt instructions. |
| **Total Inspected Examples** | **`36`** | `PENDING` | Run `python -m src.error_analysis` on the complete downloaded JSONL to get exact full-file totals and confusion matrix. |

---

## 4. Genuine Categorized Error Examples (36 Verified Rows)

All sentences, `target` JSONs, and `prediction` JSONs below are copied **verbatim** from the inspected `index: 0–1063` validation prediction records.

### A. Invalid JSON — Truncated Outputs (`6` examples)

| # | Row | Sentence (Hindi) | Expected Entities (`target`) | Predicted Output (`prediction`) | Observation |
|---:|---:|---|---|---|---|
| 1 | `13` | तीन दिनों के इस सम्मेलन का आयोजन कर्नाटक सरकार ने ' कर्नाटक नवाचार एवं प्रौद्योगिकी सोसाइटी ' ( केआईटीएस ) , कर्नाटक सरकार के इन्फॉर्मेशन टेक्नोलॉजी संबंधी विजन ग्रुप , बायोटेक्नोलॉजी एंड स्टार्टअप , सॉफ्टवेयर टेक्नोलॉजी पार्क ऑफ इंडिया ( एसटीपीआई ) और एम . एम . एक्टिव साइंस टेक कम्युनिकेशन्स के सहयोग से किया है । | `कर्नाटक सरकार (ORG)`, `कर्नाटक नवाचार एवं प्रौद्योगिकी सोसाइटी (ORG)`, `केआईटीएस (ORG)`, `कर्नाटक (LOC)`, `इन्फॉर्मेशन टेक्नोलॉजी संबंधी विजन ग्रुप (ORG)`, `बायोटेक्नोलॉजी एंड स्टार्टअप (ORG)`, `सॉफ्टवेयर टेक्नोलॉजी पार्क ऑफ इंडिया (ORG)`, `एसटीपीआई (ORG)`, `एम . एम . एक्टिव साइंस टेक कम्युनिकेशन्स (ORG)` | Truncated mid-key at `{"text": "एसटीपीआई", "type` | Long 9-entity output cut off before closing JSON. |
| 2 | `67` | ♦ तटीय और दक्षिण आंतरिक कर्नाटक में अलग - अलग स्थानों पर भारी से अत्यधिक भारी बारिश होने की संभावना है . पूर्व मध्य प्रदेश , विदर्भ , छत्तीसगढ़ , उप - हिमालयी पश्चिम बंगाल और सिक्किम , ओडिशा , अंडमान और निकोबार द्वीप समूह , अरुणाचल प्रदेश , असम और मेघालय , नागालैंड , मणिपुर , मिज़ोरम और त्रिपुरा , गुजरात क्षेत्र , मध्य महाराष्ट्र , मराठवाड़ा , कोंकण और गोवा , तटीय आंध्र प्रदेश और यनम , तेलंगाना , उत्तर आंतरिक कर्नाटक तथा केरल एवं माहे में अलग - अलग स्थानों पर भारी बारिश होने की संभावना है | 26 `LOC` entities (`तटीय`, `पूर्व मध्य प्रदेश`, ..., `माहे`) | Truncated mid-string at `{"text": "मेघालय", "type": "LOC"}, {"text": "` | Weather bulletin with 26 locations exceeded generation length limit. |
| 3 | `186` | ये ट्रेनें नई दिल्ली स्टेशन से डिब्रूगढ़ , अगरतला , हावड़ा , पटना , बिलासपुर , रांची , भुवनेश्वर , सिकंदराबाद , बेंगलुरु , चेन्नई , तिरुवनंतपुरम , मडगांव , मुंबई सेंट्रल , अहमदाबाद और जम्मू तवी तक जाएंगी । | 15 `LOC` entities (`नई दिल्ली`, ..., `जम्मू तवी`) | Truncated mid-entity at `{"text": "मुंबई स` | 15-city train list truncated inside `मुंबई सेंट्रल`. |
| 4 | `359` | समझौते पर नवी और नवीकरणीय ऊर्जा मंत्रालय , राष्ट्रीय पवन ऊर्जा संस्थान ( एनआईडब्ल्यूई ) तथा राष्ट्रीय ताप ऊर्जा निगम ( एनटीपीसी ) पावर ग्रिड कॉरपोरेशन इंडिया लिमिटेड ( पीजीसीआईएल ) , भारतीय नवीकरणीय ऊर्जा विकास एजेंसी ( आईआरईडीए ) पावर फाइनेंस कॉरपोरेशन ( पीएफसी ) , पावर ट्रेडिंग कारपोरेशन ( पीटीसी ) तथा गुजरात पावर कारपोरेशन लिमिटेड ( जीपीसीएल ) जैसे साझेदारों के समूह ने हस्ताक्षर किए । | 14 `ORG` entities (`समझौते`, ..., `जीपीसीएल`) | Truncated mid-entity at `{"text": "पावर ट्रेड` | Long list of energy agencies exceeded token cap. |
| 5 | `394` | मुंबई इंडियंसः रोहित शर्मा ( कप्तान ) जसप्रीत बुमरा , जॉस बटलर , श्रेयस गोपाल , क्रिष्णप्पा गोथम , असेला गुणरत्ने , हरभजन सिंह , मिचेल जॉनसन , कुलवंत खेजरोलिया , सिद्धेश लैड , माइकल मैकलॉगेन , लसित मलिंगा , हार्दिक पांड्या , कुणाल पांड्या , पार्थिक पटेल , केरोन पोलार्ड , निकोलस पूरन , दीपक पुनिया , नितिश राणा , अंबाती रायडू , जीतेश शर्मा , करन शर्मा , एल सिमंस , टिम साउदी , जगदीश सुचिथ , सौरभ तिवारी , विनय कुमार | 27 entities (`मुंबई` + 26 cricket players) | Truncated mid-character at `{"text": "मा` | Cricket squad list hit generation limit; notably model split names cleanly before truncating. |
| 6 | `419` | डोनर मंत्रालय के लिए फैशन डिजाइन डेवलपमेंट ( सीपीएफडीडी ) , फैशन डिजाइन एंड मैनेजमेंट ( सीपीएफडीएम ) , सूचना प्रौद्योगिकी में फैशन प्रौद्योगिकी ( सीपीएआईटी ) और निटवेअर डिजाइन और विनिर्माण ( सीपीकेडीएम ) के लिए चार वर्षीय प्रमाणपत्र कार्यक्रम की शुरूआत । | 8 `ORG` entities (`डोनर मंत्रालय के`, ..., `सीपीकेडीएम`) | Truncated mid-entity at `{"text": "सीपीकेड` | Cut off inside final acronym `सीपीकेडीएम`. |

### B. Gold-Label Noise in Machine-Projected `target` (`8` examples)

| # | Row | Sentence (Hindi) | Expected Entities (`target` — noisy) | Predicted Output (`prediction`) | Why This Is Gold-Label Noise |
|---:|---:|---|---|---|---|
| 7 | `28` | सोनम कपूर और करीना कपूर खान स्टारर फिल्म ' वीरे दी वेडिंग ' 1 जून को सिनेमाघरों में रिलीज हो चुकी है । | `सोनम कपूर और (PER)`, `करीना कपूर खान (PER)` | `सोनम कपूर (PER)`, `करीना कपूर खान (PER)` | Gold span erroneously includes conjunction `और`; model output is cleaner. |
| 8 | `44` | राष्ट्रपति चुनावः मोदी - शाह की मौजूदगी में रामनाथ कोविंद ने नामांकन भरा | `मोदी (PER)`, `रामनाथ कोविंद (PER)` | `मोदी (PER)`, `शाह (PER)`, `रामनाथ कोविंद (PER)` | Gold missed `शाह (PER)`; model correctly extracted it and is penalized as FP. |
| 9 | `56` | कोर ओलंपिक निशानेबाजों के लिए राष्ट्रीय शूटिंग शिविर डॉ . करणी सिंह शूटिंग रेंज में होगा , जैसा कि पिछले सप्ताह दो महीने ( 15 अक्टूबर - 17 दिसम्बर ) की अवधि के लिए घोषित किया गया था | `डॉ (LOC)`, `करणी सिंह शूटिंग रेंज (LOC)` | `करणी सिंह (PER)`, `शूटिंग रेंज (LOC)` | Title abbreviation `डॉ` is wrongly labeled `LOC` in gold. |
| 10 | `63` | विभिन्न जगहों पर कार्यक्रम में शामिल होने वाले पार्टी नेताओं में केंद्रीय मंत्री पीयूष गोयल , धर्मेंद्र प्रधान , उमा भारती , स्मृति इरानी , जुएल ओरांव , पुरुषोत्तम रुपाला , प्रदेश बीजेपी अध्यक्ष जीतू वाघाणी , मुख्यमंत्री विजय रुपाणी और गुजरात के कई मंत्री , विधायक तथा सांसद शामिल हैं । | Includes `बीजेपी अध्यक्ष जीतू वाघाणी , मुख्यमंत्री (ORG)` and `और गुजरात (ORG)` | `बीजेपी (ORG)`, `जीतू वाघाणी (PER)`, `विजय रुपाणी (PER)`, `गुजरात (LOC)` | Gold merges punctuation/titles and labels `और गुजरात` as `ORG`; model predictions are semantically better. |
| 11 | `110` | शिवसेना के एक नेता ने पीटीआई से बताया , ' भाजपा की तरफ से केंद्रीय मंत्री प्रकाश जावड़ेकर और पार्टी के नेता भूपेंद्र यादव अगली सरकार के गठन पर चर्चा में हिस्सा लेने वाले थे , जबकि शिवसेना की ओर से सुभाष देसाई और संजय राउत शामिल होने वाले थे । | Misses `पीटीआई`; includes rest cleanly | Extracts `पीटीआई (ORG)` plus all other gold entities | Machine-projected gold missed major news agency `पीटीआई`. |
| 12 | `198` | यह बतौर निर्देशक चोपड़ा की चौथी फिल्म है । | `यह (ORG)`, `चोपड़ा (PER)` | `चोपड़ा (PER)` | Pronoun `यह` wrongly tagged as `ORG` in gold. |
| 13 | `278` | तमिलनाडु के मंत्रियों की रक्षा मंत्री निर्मला सीतारमण और वित्त मंत्री अरुण जेटली और केंद्रीय मंत्री पोन राधाकृष्णन के साथ चेन्नई में तमिलनाडु के मुख्यमंत्री एडाप्पडी पलनीस्वामी के साथ चेन्नई में हाल ही में हुई बैठकों के बाद यह अटकलें लगाई जाने लगी कि दोनों पक्षों के बीच गठबंधन के लिए बातचीत चल रही है । | Includes `पोन राधाकृष्णन के साथ (PER)`, `में (PER)`, `के मुख्यमंत्री (PER)` | `पोन राधाकृष्णन (PER)`, `चेन्नई (LOC)` (×2), `एडाप्पडी पलनीस्वामी (PER)` | Postposition `में` tagged as `PER` in gold; alignment projection error. |
| 14 | `734` | साथ ही , अमेरिकी वित्त विभाग ने लश्कर - ए - तैयबा के दो शीर्ष नेताओं मुहम्मद सरवर और शाहिद महमूद को वैश्विक आतंकवादी घोषित किया . | `अमेरिकी वित्त विभाग (ORG)`, `के (ORG)`, `मुहम्मद सरवर (PER)`, `शाहिद महमूद (PER)` | `अमेरिकी वित्त विभाग (ORG)`, `लश्कर - ए - तैयबा (LOC)`, `मुहम्मद सरवर (PER)`, `शाहिद महमूद (PER)` | Postposition `के` labeled `ORG` in gold, while actual org `लश्कर - ए - तैयबा` was missed in gold. |

### C. Wrong Entity Type (`6` examples)

| # | Row | Sentence (Hindi) | Expected Entity (`target`) | Predicted Entity (`prediction`) | Swap |
|---:|---:|---|---|---|---|
| 15 | `20` | दर्शकों के लिए शुक्रवार , शनिवार और रविवार को बिना किसी भोजनावकाश के सुबह 0900 बजे से शाम 0400 बजे तक राष्ट्रपति भवन खुला रहेगा । | `राष्ट्रपति (PER)` | `राष्ट्रपति (ORG)` | `PER → ORG` (also partial span of `राष्ट्रपति भवन`) |
| 16 | `22` | ' गाडगिल ने कहा , लेनदेन के डिजिटलीकरण की आवश्यकताओं में लंबे और व्यापक शोध का ये परिणाम है , हम मानते हैं कि ' InstaBIZ ' आज देश में बैंकों के बीच उपलब्ध सबसे व्यापक डिजिटल प्लेटफॉर्म है । | `गाडगिल (PER)` | `गाडगिल (ORG)` | `PER → ORG` (person surname misclassified) |
| 17 | `24` | नेहरू विज्ञान केंद्र , मुंबई द्वारा आयोजित ऑनलाइन लॉकडाउन व्याख्यान में विज्ञान और प्रौद्योगिकी के क्षेत्र में भारत की प्रगति की चर्चा करते हुए उन्होंने कहा , 22 साल पहले हुए परमाणु परीक्षण की याद में राष्ट्रीय प्रौद्योगिकी दिवस मनाया जाता है , जिन्होंने हमें राष्ट्रीय सुरक्षा प्रदान की थी ' । | `नेहरू विज्ञान केंद्र (LOC)` | `नेहरू विज्ञान केंद्र (ORG)` | `LOC → ORG` (genuine ambiguity: institution vs. venue) |
| 18 | `188` | पुलिस के अनुसार मृतक की पहचान पंकज के रूप में हुई । | `पंकज (PER)` | `पंकज (LOC)` | `PER → LOC` (common Indian first name misclassified) |
| 19 | `218` | डॉ . अज़ीज कुरैशी , उत्तराखंड के राज्यपाल को स्थानांतरित करते हुए उनके शेष कार्यकाल के लिए मिज़ोरम का राज्यपाल नियुक्त किया जाता है । | `मिज़ोरम (LOC)` | `मिज़ोरम (ORG)` | `LOC → ORG` (Indian state misclassified as `ORG`) |
| 20 | `303` | ( फोटो साभारः रूपेश कुमार सिंह / फेसबुक ) | `फेसबुक (PER)` | `फेसबुक (ORG)` | `PER → ORG` (gold is also wrong here; model got `ORG` right) |

### D. Boundary Errors (`6` examples)

| # | Row | Sentence (Hindi) | Expected Entity (`target`) | Predicted Entity (`prediction`) | Observation |
|---:|---:|---|---|---|---|
| 21 | `8` | पहले मौखिक संयुक्त राज्य अमेरिका के बाहर शुरू की गर्भनिरोधक 1 जनवरी 1961 को ऑस्ट्रेलिया में है Schering ( norethindrone एसीटेट 4 मिलीग्राम + ethinyl estradiol 50 μg ) Anovlar था । | `संयुक्त राज्य अमेरिका (LOC)` | `अमेरिका (LOC)` | Truncated multi-word country name. |
| 22 | `17` | राष्ट्रपति श्री प्रणब मुखर्जी ने राष्ट्रपति भवन में आयोजित रक्षा अलंकरण समारोह में आज ( 02 मई 2014 ) शौर्य पुरस्कार और विशिष्ट सेवा अलंकरण प्रदान किए । | `प्रणब मुखर्जी (PER)` | `श्री प्रणब मुखर्जी (PER)` | Extra honorific `श्री` included in predicted span. |
| 23 | `117` | इस अवसर पर , डॉ . जितेंद्र सिंह ने कहा कि जम्मू - कश्मीर मेरा संसदीय क्षेत्र है और पूर्वोत्तर मेरा आधिकारिक निर्वाचन क्षेत्र है | `जम्मू - कश्मीर (LOC)` | `जम्मू (LOC)`, `कश्मीर (LOC)` | Hyphenated single span split into two spans. |
| 24 | `128` | परंतु जैव विज्ञानियों को बैलीगंज सर्कुलर रोड़ स्थित सर तारकनाथ पालित के आवास - भवनों में स्थान मिला । | `बैलीगंज सर्कुलर रोड़ (LOC)`, `तारकनाथ पालित (PER)` | `बैलीगंज (LOC)`, `सर तारकनाथ पालित (PER)` | Both truncated location and extra title `सर`. |
| 25 | `134` | श्री सिंह ने कहा कि प्रधानमंत्री नरेंद्र मोदी ने वर्ष 2022 तक किसानों की आय को दोगुना करने का लक्ष्य निर्धारित किया है । | `श्री सिंह (PER)` | `सिंह (PER)` | Inconsistent honorific convention: gold included `श्री` here unlike row 17. |
| 26 | `212` | ए2एन ब्रॉडकास्टिंग लिमिटेड ने पिछले साल 2,000 रुपये का नुकसान दिखाया गया है | `ए2एन ब्रॉडकास्टिंग लिमिटेड (ORG)` | `ए2एन (ORG)`, `ब्रॉडकास्टिंग लिमिटेड (ORG)` | Single company name split into two separate `ORG` entities. |

### E. Missed Entities — False Negatives (`5` examples)

| # | Row | Sentence (Hindi) | Expected Entities (`target`) | Predicted Output (`prediction`) | Missed Entity |
|---:|---:|---|---|---|---|
| 27 | `9` | प्रेषित पौलुस ने भजन 40:8 में दिए शब्दों को मसीहा या ख्रिस्त पर लागू करते हुए लिखाः " जब मसीह [ यीशु ] दुनिया में आया तो उसने कहाः ' बलिदान और चढ़ावा तू ने नहीं चाहा , मगर तू ने मेरे लिए एक शरीर तैयार किया । | `पौलुस (PER)`, `मसीहा (PER)`, `ख्रिस्त (PER)`, `यीशु (PER)` | `मसीह (PER)`, `यीशु (PER)` | Missed `पौलुस`, `मसीहा`, `ख्रिस्त`. |
| 28 | `73` | वहीं ऑनलाइन स्ट्रीमिंग हॉटस्टार पर उपलब्ध होगी । | `हॉटस्टार (ORG)` | `{"entities": []}` | Missed streaming platform `हॉटस्टार`. |
| 29 | `139` | फेसबुक ने उच्च न्यायालय के समक्ष दलील दी कि उसने बॉयज लॉकर रूम जैसे किसी कथित अवैध समूह ( ग्रुप ) को वह अपने मंच से नहीं हटा सकता क्योंकि इस तरह के अकाउंट को हटाना या उन तक पहुंच को ब्लॉक करना सूचना प्रौद्योगिकी ( आईटी ) अधिनियम के मुताबिक सरकार के विवेकाधीन शक्तियों के दायरे में आता है । | `फेसबुक (ORG)` | `उच्च न्यायालय (ORG)`, `बॉयज लॉकर रूम (LOC)` | Missed `फेसबुक (ORG)`. |
| 30 | `482` | हार्दिक पहले से ही टीम में थे । | `हार्दिक (PER)` | `{"entities": []}` | Missed short single-word person name `हार्दिक`. |
| 31 | `538` | फ़िल्म 15 जनवरी से नेटफ्लिक्स पर स्ट्रीम की जाएगी । | `नेटफ्लिक्स (ORG)` | `{"entities": []}` | Missed streaming brand `नेटफ्लिक्स`. |

### F. False Positives — Spurious Entities (`5` examples)

| # | Row | Sentence (Hindi) | Expected Entities (`target`) | Predicted Output (`prediction`) | Spurious Prediction |
|---:|---:|---|---|---|---|
| 32 | `1` | 2015 - 16 के फाइनेंशियल ईयर में ओवीएल का नेट लॉस 2,093.5 करोड़ रुपये का था । | `ओवीएल (ORG)` | `ओवीएल (ORG)`, `लॉस (LOC)` | Common English loanword `लॉस` (loss) tagged as `LOC`. |
| 33 | `4` | पीठ ने कहा , ' आप बीमा पालिसी चाहते हैं , आप निजी कंपनी के पास जाते हैं । | `{"entities": []}` | `पीठ (ORG)`, `बीमा पालिसी (ORG)` | Generic nouns tagged as `ORG`. |
| 34 | `7` | ' उन्होंने बताया कि अगला टारगेट बंगाल है । | `बंगाल (LOC)` | `टारगेट (LOC)`, `बंगाल (LOC)` | Common noun `टारगेट` (target) tagged as `LOC`. |
| 35 | `42` | यह दिनदहाड़े किया जाता है । | `{"entities": []}` | `दिनदहाड़े (LOC)` | Adverb `दिनदहाड़े` (in broad daylight) tagged as `LOC`. |
| 36 | `135` | पुलवामा में आत्मघाती आतंकवादी हमले के बाद पूरा देश गम और गुस्से में है . | `पुलवामा (LOC)` | `पुलवामा (LOC)`, `गम (LOC)`, `गुस्से (LOC)` | Abstract emotion nouns `गम` and `गुस्से` tagged as `LOC`. |

---

## 5. How to Generate Full-File Aggregate Counts Locally

Once your validation download (and final `outputs/predictions.jsonl`) finishes, run:

```bash
python -m src.error_analysis \
    --predictions outputs/val_predictions_10k.jsonl \
    --gold outputs/val_predictions_10k.jsonl \
    --output-json outputs/error_analysis/val_10k_errors.json \
    --output-md outputs/error_analysis/val_10k_errors.md \
    --max-examples 40
```

This fills in the exact full-file counts and the `PER`/`ORG`/`LOC` confusion matrix without any manual counting.
