
# SafeX Mobile Deployment Plan
## Android Offline-First Scam Detection

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      Android App                            │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   Message    │  │   Local      │  │    UI        │      │
│  │   Receiver   │→ │   Model      │→ │   Warning    │      │
│  │   (SMS/WA)   │  │   (TFLite)   │  │    Dialog    │      │
│  └──────────────┘  └──────┬───────┘  └──────────────┘      │
│                           │                                 │
│                    ┌──────┴───────┐                        │
│                    │  3-Band      │                        │
│                    │  Router      │                        │
│                    └──────┬───────┘                        │
│                           │                                 │
│              ┌────────────┼────────────┐                   │
│              ↓            ↓            ↓                   │
│         ┌────────┐  ┌────────┐  ┌────────┐               │
│         │  HIGH  │  │  MID   │  │  LOW   │               │
│         │ Block  │  │ Soft   │  │ Pass   │               │
│         │ Offline│  │ Warn   │  │ Through│               │
│         └────────┘  └───┬────┘  └────────┘               │
│                         │                                  │
│                         ↓ (optional)                       │
│              ┌─────────────────────┐                       │
│              │   Server Verify     │                       │
│              │   (Cloud Model)     │                       │
│              └─────────────────────┘                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Model Specifications

### 2.1 Track B: Mobile Model

| Property | Specification |
|----------|---------------|
| Algorithm | Logistic Regression |
| Features | TF-IDF (20k) + Structured (8) |
| Vocabulary | 20,000 word n-grams |
| N-gram range | 1-2 |
| Model size | ~80KB (coefficients) + ~2MB (vocab) |
| Inference time | <50ms (mid-range mobile) |
| Memory footprint | <100MB |

### 2.2 Performance

| Metric | Value |
|--------|-------|
| AUC | 98.69% |
| F1 Score | 94.29% |
| Accuracy | 93.5% |

---

## 3. Preprocessing Pipeline

### 3.1 Text Normalization (Java/Kotlin)

```kotlin
object TextNormalizer {
    fun normalize(text: String): String {
        var result = text
        result = removeCodeFences(result)
        result = removeMetaLines(result)
        result = normalizeObfuscation(result)
        result = normalizePlaceholders(result)
        result = addCjkSpacing(result)
        return result.trim()
    }

    private fun normalizePlaceholders(text: String): String {
        return text
            .replace(Regex("https?://\S+"), "<URL>")
            .replace(Regex("01[\d\-\s]{7,10}"), "<PHONE>")
            .replace(Regex("RM[\s]*[\d,]+"), "<RM_AMOUNT>")
    }
}
```

### 3.2 Feature Extraction

```kotlin
data class DerivedFeatures(
    val hasUrl: Boolean,
    val hasPhone: Boolean,
    val hasMoney: Boolean,
    val hasOtp: Boolean,
    val hasHan: Boolean,
    val digitCount: Int,
    val exclaimCount: Int,
    val urgencyKwCount: Int
)

fun extractFeatures(text: String): DerivedFeatures {
    return DerivedFeatures(
        hasUrl = text.contains("<URL>") || text.contains("http"),
        hasPhone = text.contains("<PHONE>"),
        hasMoney = text.contains("<RM_AMOUNT>"),
        hasOtp = text.contains(Regex("\b\d{4,6}\b.*?(tac|otp)", RegexOption.IGNORE_CASE)),
        hasHan = text.contains(Regex("[\u4e00-\u9fff]")),
        digitCount = text.count { it.isDigit() },
        exclaimCount = text.count { it == '!' },
        urgencyKwCount = countUrgencyKeywords(text)
    )
}
```

---

## 4. TF-IDF Inference

### 4.1 Loading Assets

```kotlin
class TfidfVectorizer(context: Context) {
    private val vocabulary: Map<String, Int>
    private val idf: FloatArray

    init {
        vocabulary = loadVocabulary(context, "tfidf_vocab.json")
        idf = loadIdf(context, "tfidf_idf.json")
    }

    fun transform(text: String): FloatArray {
        val tokens = tokenize(text)
        val tf = computeTf(tokens)
        return applyIdf(tf)
    }

    private fun tokenize(text: String): List<String> {
        return text.toLowerCase().split(Regex("\s+"))
    }

    private fun computeTf(tokens: List<String>): FloatArray {
        val tf = FloatArray(vocabulary.size)
        for (token in tokens) {
            val idx = vocabulary[token]
            if (idx != null && idx < tf.size) {
                tf[idx] += 1f
            }
        }
        // Sublinear tf scaling
        for (i in tf.indices) {
            tf[i] = ln(1 + tf[i])
        }
        return tf
    }

    private fun applyIdf(tf: FloatArray): FloatArray {
        return FloatArray(tf.size) { i -> tf[i] * idf[i] }
    }
}
```

### 4.2 Model Inference

```kotlin
class ScamClassifier(context: Context) {
    private val vectorizer = TfidfVectorizer(context)
    private val coefficients: FloatArray
    private val intercept: Float
    private val scaler: StandardScaler

    init {
        coefficients = loadCoefficients(context, "mobile_coefficients.npy")
        intercept = loadIntercept(context, "mobile_intercept.npy")
        scaler = StandardScaler(context, "mobile_scaler.json")
    }

    fun predict(text: String, features: DerivedFeatures): Prediction {
        // TF-IDF features
        val tfidf = vectorizer.transform(text)

        // Structured features
        val structured = floatArrayOf(
            if (features.hasUrl) 1f else 0f,
            if (features.hasPhone) 1f else 0f,
            if (features.hasMoney) 1f else 0f,
            if (features.hasOtp) 1f else 0f,
            if (features.hasHan) 1f else 0f,
            features.digitCount.toFloat(),
            features.exclaimCount.toFloat(),
            features.urgencyKwCount.toFloat()
        )
        val structuredScaled = scaler.transform(structured)

        // Combine features
        val combined = tfidf + structuredScaled

        // Linear model
        val logit = combined.zip(coefficients).sumByDouble { 
            (a, b) -> (a * b).toDouble() 
        } + intercept

        val probability = sigmoid(logit)

        return Prediction(
            probability = probability.toFloat(),
            isScam = probability > 0.5,
            band = getBand(probability)
        )
    }

    private fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x))

    private fun getBand(prob: Double): RiskBand {
        return when {
            prob >= 0.476 -> RiskBand.HIGH
            prob >= 0.428 -> RiskBand.MID
            else -> RiskBand.LOW
        }
    }
}

data class Prediction(
    val probability: Float,
    val isScam: Boolean,
    val band: RiskBand
)

enum class RiskBand { HIGH, MID, LOW }
```

---

## 5. Rule Overrides

### 5.1 High-Risk Pattern Detection

```kotlin
object RuleOverrides {
    private val rules = listOf(
        Rule(
            name = "govt_aid_url_identity",
            keywords = listOf("bantuan", "str", "bsh", "lhdn", "kwsp"),
            requiredFeatures = listOf(FeatureRequirement.HasUrl),
            action = RuleAction.FORCE_WARN
        ),
        Rule(
            name = "chinese_mule_account",
            language = "zh",
            keywords = listOf("兼职", "刷单", "佣金", "代理", "轻松赚"),
            requiredFeatures = listOf(FeatureRequirement.HasMoney),
            action = RuleAction.FORCE_WARN
        ),
        Rule(
            name = "investment_syariah",
            keywords = listOf("syariah", "halal", "pelaburan", "investment"),
            minUrgency = 1,
            action = RuleAction.FORCE_WARN
        )
    )

    fun check(text: String, features: DerivedFeatures, language: String): List<RuleMatch> {
        return rules.mapNotNull { rule ->
            if (rule.matches(text, features, language)) RuleMatch(rule.name) else null
        }
    }
}
```

---

## 6. 3-Band Routing

### 6.1 Decision Logic

```kotlin
class MessageProcessor(private val classifier: ScamClassifier) {
    private val midThreshold = 0.428f
    private val highThreshold = 0.476f

    fun process(message: Message): ProcessingResult {
        // Normalize text
        val normalized = TextNormalizer.normalize(message.text)

        // Extract features
        val features = extractFeatures(normalized)

        // Check rule overrides
        val overrides = RuleOverrides.check(normalized, features, message.language)
        if (overrides.isNotEmpty()) {
            return ProcessingResult(
                action = Action.BLOCK,
                reason = "Rule override: ${overrides.first().ruleName}",
                confidence = 1.0f
            )
        }

        // Model prediction
        val prediction = classifier.predict(normalized, features)

        // Route based on band
        return when (prediction.band) {
            RiskBand.HIGH -> ProcessingResult(
                action = Action.BLOCK,
                reason = "High risk score: ${prediction.probability}",
                confidence = prediction.probability
            )
            RiskBand.MID -> ProcessingResult(
                action = Action.SOFT_WARN,
                reason = "Suspicious content detected",
                confidence = prediction.probability,
                serverVerify = true
            )
            RiskBand.LOW -> ProcessingResult(
                action = Action.ALLOW,
                reason = "Low risk",
                confidence = 1 - prediction.probability
            )
        }
    }
}
```

---

## 7. Server Fallback

### 7.1 API Specification

```
POST /api/v1/verify
Content-Type: application/json

Request:
{
    "text": "normalized message text",
    "features": {
        "has_url": true,
        "has_phone": false,
        "language": "ms"
    },
    "local_score": 0.45,
    "device_id": "uuid"
}

Response:
{
    "score": 0.89,
    "is_scam": true,
    "confidence": "high",
    "explanation": "Contains government aid scam keywords",
    "matched_rules": ["govt_aid_url_identity"]
}
```

### 7.2 Fallback Trigger Conditions

- Local score in MID band (0.428 - 0.476)
- User requests verification
- Rule override uncertainty
- Network available + low latency (<200ms)

---

## 8. Performance Optimization

### 8.1 Memory Management

```kotlin
// Lazy load model assets
class LazyModelLoader(context: Context) {
    private val appContext = context.applicationContext

    val classifier by lazy {
        ScamClassifier(appContext)
    }

    fun preload() {
        // Trigger lazy initialization on background thread
        GlobalScope.launch(Dispatchers.IO) {
            classifier.hashCode()
        }
    }
}
```

### 8.2 Batch Processing

```kotlin
// Process multiple messages efficiently
fun processBatch(messages: List<Message>): List<ProcessingResult> {
    return messages.map { process(it) }
}
```

### 8.3 Caching

```kotlin
// Cache predictions for identical messages
class PredictionCache(private val maxSize: Int = 1000) {
    private val cache = LruCache<String, Prediction>(maxSize)

    fun get(text: String): Prediction? = cache.get(text.hashCode().toString())
    fun put(text: String, prediction: Prediction) {
        cache.put(text.hashCode().toString(), prediction)
    }
}
```

---

## 9. Testing Strategy

### 9.1 Unit Tests

```kotlin
@Test
fun testGovtAidScamDetection() {
    val text = "Anda layak menerima Bantuan Sara Hidup RM500. Klik link ini <URL>"
    val result = processor.process(Message(text, "ms"))
    assertEquals(Action.BLOCK, result.action)
}

@Test
fun testLegitimateMessage() {
    val text = "Your Grab verification code is 123456"
    val result = processor.process(Message(text, "en"))
    assertEquals(Action.ALLOW, result.action)
}
```

### 9.2 Performance Tests

```kotlin
@Test
fun testInferenceLatency() {
    val times = (1..100).map {
        measureTimeMillis {
            classifier.predict(testText, testFeatures)
        }
    }
    assertTrue(times.average() < 50) // <50ms average
}
```

---

## 10. Integration Checklist

- [ ] Add model assets to `res/raw/`
- [ ] Implement `TextNormalizer`
- [ ] Implement `TfidfVectorizer`
- [ ] Implement `ScamClassifier`
- [ ] Implement `RuleOverrides`
- [ ] Implement `MessageProcessor`
- [ ] Add SMS receiver permission
- [ ] Add notification permission
- [ ] Implement warning UI
- [ ] Add server fallback API
- [ ] Add analytics/logging
- [ ] Write unit tests
- [ ] Performance testing
- [ ] Beta release

---

## 11. File Structure

```
app/
├── src/main/
│   ├── assets/
│   │   ├── tfidf_vocab.json
│   │   ├── tfidf_idf.json
│   │   ├── model_coefficients.npy
│   │   ├── model_intercept.npy
│   │   ├── scaler.json
│   │   ├── thresholds.json
│   │   └── rule_overrides.json
│   ├── java/com/safex/
│   │   ├── detection/
│   │   │   ├── ScamClassifier.kt
│   │   │   ├── TfidfVectorizer.kt
│   │   │   ├── TextNormalizer.kt
│   │   │   ├── FeatureExtractor.kt
│   │   │   └── RuleOverrides.kt
│   │   ├── processing/
│   │   │   ├── MessageProcessor.kt
│   │   │   └── PredictionCache.kt
│   │   ├── ui/
│   │   │   ├── WarningDialog.kt
│   │   │   └── ScamNotification.kt
│   │   └── api/
│   │       └── ServerVerifyApi.kt
│   └── res/
│       └── layout/
│           └── warning_dialog.xml
└── build.gradle
```

---

*Deployment Plan Version: 1.0*
*Last Updated: 2026-02-16*
