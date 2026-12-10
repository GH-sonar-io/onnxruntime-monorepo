/*
 * Licensed under the MIT License.
 */
package ai.onnxruntime;

import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.SecureRandom;
import java.security.Signature;
import java.security.spec.ECGenParameterSpec;
import javax.crypto.Cipher;
import javax.crypto.KeyAgreement;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/**
 * Sample cryptographic usage that is not post-quantum ready, so that the CBOM of this project
 * shows assets to migrate.
 *
 * <p>RSA, DSA, ECDSA, ECDH and Diffie-Hellman are broken by a quantum computer running Shor's
 * algorithm. AES-128 keeps only 64 bits of security against Grover's algorithm.
 */
final class QuantumVulnerableCryptoSample {

  private static final byte[] MESSAGE = "onnxruntime".getBytes(StandardCharsets.UTF_8);
  private static final int GCM_TAG_BITS = 128;
  private static final int GCM_IV_BYTES = 12;

  private QuantumVulnerableCryptoSample() {}

  /**
   * Signs a message with RSA-2048 and SHA-256.
   *
   * @return The signature.
   * @throws GeneralSecurityException If RSA is not available.
   */
  static byte[] rsaSign() throws GeneralSecurityException {
    KeyPairGenerator generator = KeyPairGenerator.getInstance("RSA");
    generator.initialize(2048);
    KeyPair keyPair = generator.generateKeyPair();
    Signature signature = Signature.getInstance("SHA256withRSA");
    signature.initSign(keyPair.getPrivate());
    signature.update(MESSAGE);
    return signature.sign();
  }

  /**
   * Encrypts a message with RSA-2048 and OAEP padding.
   *
   * @return The ciphertext.
   * @throws GeneralSecurityException If RSA-OAEP is not available.
   */
  static byte[] rsaEncrypt() throws GeneralSecurityException {
    KeyPairGenerator generator = KeyPairGenerator.getInstance("RSA");
    generator.initialize(2048);
    KeyPair keyPair = generator.generateKeyPair();
    Cipher cipher = Cipher.getInstance("RSA/ECB/OAEPWithSHA-256AndMGF1Padding");
    cipher.init(Cipher.ENCRYPT_MODE, keyPair.getPublic());
    return cipher.doFinal(MESSAGE);
  }

  /**
   * Signs a message with ECDSA on the P-256 curve.
   *
   * @return The signature.
   * @throws GeneralSecurityException If ECDSA is not available.
   */
  static byte[] ecdsaSign() throws GeneralSecurityException {
    KeyPair keyPair = ecKeyPair();
    Signature signature = Signature.getInstance("SHA256withECDSA");
    signature.initSign(keyPair.getPrivate());
    signature.update(MESSAGE);
    return signature.sign();
  }

  /**
   * Agrees on a shared secret with ECDH on the P-256 curve.
   *
   * @return The shared secret.
   * @throws GeneralSecurityException If ECDH is not available.
   */
  static byte[] ecdhAgree() throws GeneralSecurityException {
    KeyPair local = ecKeyPair();
    KeyPair remote = ecKeyPair();
    KeyAgreement agreement = KeyAgreement.getInstance("ECDH");
    agreement.init(local.getPrivate());
    agreement.doPhase(remote.getPublic(), true);
    return agreement.generateSecret();
  }

  /**
   * Generates a 2048-bit Diffie-Hellman key pair.
   *
   * @return The key pair.
   * @throws GeneralSecurityException If Diffie-Hellman is not available.
   */
  static KeyPair diffieHellmanKeyPair() throws GeneralSecurityException {
    KeyPairGenerator generator = KeyPairGenerator.getInstance("DH");
    generator.initialize(2048);
    return generator.generateKeyPair();
  }

  /**
   * Signs a message with DSA-2048 and SHA-256.
   *
   * @return The signature.
   * @throws GeneralSecurityException If DSA is not available.
   */
  static byte[] dsaSign() throws GeneralSecurityException {
    KeyPairGenerator generator = KeyPairGenerator.getInstance("DSA");
    generator.initialize(2048);
    KeyPair keyPair = generator.generateKeyPair();
    Signature signature = Signature.getInstance("SHA256withDSA");
    signature.initSign(keyPair.getPrivate());
    signature.update(MESSAGE);
    return signature.sign();
  }

  /**
   * Encrypts a message with AES-128 in GCM mode.
   *
   * @return The ciphertext.
   * @throws GeneralSecurityException If AES-GCM is not available.
   */
  static byte[] aes128Encrypt() throws GeneralSecurityException {
    KeyGenerator generator = KeyGenerator.getInstance("AES");
    generator.init(128);
    SecretKey key = generator.generateKey();
    byte[] iv = new byte[GCM_IV_BYTES];
    new SecureRandom().nextBytes(iv);
    Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
    cipher.init(Cipher.ENCRYPT_MODE, key, new GCMParameterSpec(GCM_TAG_BITS, iv));
    return cipher.doFinal(MESSAGE);
  }

  private static KeyPair ecKeyPair() throws GeneralSecurityException {
    KeyPairGenerator generator = KeyPairGenerator.getInstance("EC");
    generator.initialize(new ECGenParameterSpec("secp256r1"));
    return generator.generateKeyPair();
  }
}
