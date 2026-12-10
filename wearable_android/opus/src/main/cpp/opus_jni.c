#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <opus.h>

#define MAX_OPUS_PACKET_BYTES 4000

JNIEXPORT jlong JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeCreateEncoder(
    JNIEnv *env,
    jclass clazz,
    jint sample_rate,
    jint channels,
    jint bitrate
) {
    (void)env;
    (void)clazz;
    int err = 0;
    OpusEncoder *enc = opus_encoder_create((opus_int32)sample_rate, (int)channels, OPUS_APPLICATION_VOIP, &err);
    if (enc == NULL || err != OPUS_OK) {
        return 0L;
    }
    if (bitrate > 0) {
        opus_encoder_ctl(enc, OPUS_SET_BITRATE((opus_int32)bitrate));
    }
    opus_encoder_ctl(enc, OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE));
    opus_encoder_ctl(enc, OPUS_SET_INBAND_FEC(1));
    opus_encoder_ctl(enc, OPUS_SET_PACKET_LOSS_PERC(5));
    return (jlong)(intptr_t)enc;
}

JNIEXPORT void JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeDestroyEncoder(
    JNIEnv *env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    OpusEncoder *enc = (OpusEncoder *)(intptr_t)handle;
    if (enc != NULL) {
        opus_encoder_destroy(enc);
    }
}

JNIEXPORT void JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeResetEncoder(
    JNIEnv *env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    OpusEncoder *enc = (OpusEncoder *)(intptr_t)handle;
    if (enc != NULL) {
        opus_encoder_ctl(enc, OPUS_RESET_STATE);
    }
}

JNIEXPORT jbyteArray JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeEncode(
    JNIEnv *env,
    jclass clazz,
    jlong handle,
    jshortArray pcm_array,
    jint frame_size_samples
) {
    (void)clazz;
    OpusEncoder *enc = (OpusEncoder *)(intptr_t)handle;
    if (enc == NULL || pcm_array == NULL || frame_size_samples <= 0) {
        return NULL;
    }

    jshort *pcm = (*env)->GetShortArrayElements(env, pcm_array, NULL);
    if (pcm == NULL) {
        return NULL;
    }

    unsigned char out_buf[MAX_OPUS_PACKET_BYTES];
    opus_int32 encoded_len = opus_encode(
        enc,
        (const opus_int16 *)pcm,
        (int)frame_size_samples,
        out_buf,
        MAX_OPUS_PACKET_BYTES
    );

    (*env)->ReleaseShortArrayElements(env, pcm_array, pcm, JNI_ABORT);

    if (encoded_len < 0) {
        return NULL;
    }

    jbyteArray result = (*env)->NewByteArray(env, (jsize)encoded_len);
    if (result != NULL) {
        (*env)->SetByteArrayRegion(env, result, 0, (jsize)encoded_len, (const jbyte *)out_buf);
    }
    return result;
}

JNIEXPORT jlong JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeCreateDecoder(
    JNIEnv *env,
    jclass clazz,
    jint sample_rate,
    jint channels
) {
    (void)env;
    (void)clazz;
    int err = 0;
    OpusDecoder *dec = opus_decoder_create((opus_int32)sample_rate, (int)channels, &err);
    if (dec == NULL || err != OPUS_OK) {
        return 0L;
    }
    return (jlong)(intptr_t)dec;
}

JNIEXPORT void JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeDestroyDecoder(
    JNIEnv *env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    OpusDecoder *dec = (OpusDecoder *)(intptr_t)handle;
    if (dec != NULL) {
        opus_decoder_destroy(dec);
    }
}

JNIEXPORT void JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeResetDecoder(
    JNIEnv *env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    OpusDecoder *dec = (OpusDecoder *)(intptr_t)handle;
    if (dec != NULL) {
        opus_decoder_ctl(dec, OPUS_RESET_STATE);
    }
}

JNIEXPORT jshortArray JNICALL
Java_com_vibherpunk_wearable_opus_OpusCodec_nativeDecode(
    JNIEnv *env,
    jclass clazz,
    jlong handle,
    jbyteArray opus_packet,
    jint max_frame_samples,
    jint channels
) {
    (void)clazz;
    OpusDecoder *dec = (OpusDecoder *)(intptr_t)handle;
    if (dec == NULL || max_frame_samples <= 0 || channels <= 0) {
        return NULL;
    }

    jint total_samples = max_frame_samples * channels;
    opus_int16 *pcm_buf = (opus_int16 *)malloc((size_t)total_samples * sizeof(opus_int16));
    if (pcm_buf == NULL) {
        return NULL;
    }

    int decoded_samples = 0;
    if (opus_packet == NULL) {
        decoded_samples = opus_decode(dec, NULL, 0, pcm_buf, (int)max_frame_samples, 0);
    } else {
        jsize pkt_len = (*env)->GetArrayLength(env, opus_packet);
        jbyte *pkt_bytes = (*env)->GetByteArrayElements(env, opus_packet, NULL);
        if (pkt_bytes == NULL) {
            free(pcm_buf);
            return NULL;
        }
        decoded_samples = opus_decode(
            dec,
            (const unsigned char *)pkt_bytes,
            (opus_int32)pkt_len,
            pcm_buf,
            (int)max_frame_samples,
            0
        );
        (*env)->ReleaseByteArrayElements(env, opus_packet, pkt_bytes, JNI_ABORT);
    }

    if (decoded_samples < 0) {
        free(pcm_buf);
        return NULL;
    }

    jint out_len = (jint)decoded_samples * channels;
    jshortArray result = (*env)->NewShortArray(env, out_len);
    if (result != NULL) {
        (*env)->SetShortArrayRegion(env, result, 0, out_len, (const jshort *)pcm_buf);
    }
    free(pcm_buf);
    return result;
}
