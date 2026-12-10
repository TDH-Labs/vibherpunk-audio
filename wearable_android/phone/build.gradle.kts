import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

val sharedApplicationId = providers.gradleProperty("VIBHERPUNK_APPLICATION_ID").get()
val appVersionCode = providers.gradleProperty("VIBHERPUNK_VERSION_CODE").get().toInt()
val appVersionName = providers.gradleProperty("VIBHERPUNK_VERSION_NAME").get()

// Resolve release signing from a machine-persistent file outside ephemeral git worktrees
// so :phone and :wear keep matching Wear OS DataLayer signing certificates across rebuilds.
val signingPropsFile = listOfNotNull(
    providers.gradleProperty("VIBHERPUNK_SIGNING_PROPS").orNull?.let { file(it) },
    System.getenv("VIBHERPUNK_SIGNING_PROPS")?.takeIf { it.isNotBlank() }?.let { file(it) },
    file("${System.getProperty("user.home")}/.android/vibherpunk-signing.properties"),
    rootProject.file("signing.properties"),
).firstOrNull { it.exists() }
val useLocalSigningForDebug = providers.gradleProperty("vibherpunkUseLocalSigningForDebug")
    .map { it.equals("true", ignoreCase = true) }
    .getOrElse(false)
val signingProps = Properties().apply {
    if (signingPropsFile != null) {
        signingPropsFile.inputStream().use { load(it) }
    }
}

android {
    namespace = "com.vibherpunk.wearable.phone"
    compileSdk = 35

    defaultConfig {
        applicationId = sharedApplicationId
        minSdk = 26
        targetSdk = 35
        versionCode = appVersionCode
        versionName = appVersionName
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("armeabi-v7a", "arm64-v8a")
        }
    }

    signingConfigs {
        if (signingPropsFile != null) {
            create("local") {
                storeFile = file(signingProps.getProperty("storeFile"))
                storePassword = signingProps.getProperty("storePassword")
                keyAlias = signingProps.getProperty("keyAlias")
                keyPassword = signingProps.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        debug {
            // Keep debug builds on the shared machine Android debug keystore by default so
            // watch and phone debug APKs never drift across worktrees.
            if (useLocalSigningForDebug && signingPropsFile != null) {
                signingConfig = signingConfigs.getByName("local")
            }
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            if (signingPropsFile != null) {
                signingConfig = signingConfigs.getByName("local")
            }
        }
    }

    buildFeatures {
        viewBinding = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    kotlinOptions {
        jvmTarget = "21"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation(project(":protocol"))
    implementation(project(":opus"))

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")

    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    // Optional on GrapheneOS: WatchDataLayerTransport checks Node.isNearby == true and degrades cleanly if absent.
    implementation("com.google.android.gms:play-services-wearable:18.2.0")

    testImplementation(kotlin("test"))
    testImplementation("junit:junit:4.13.2")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.9.0")
}
