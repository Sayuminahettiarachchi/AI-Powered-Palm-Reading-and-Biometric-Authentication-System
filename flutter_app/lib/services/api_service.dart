import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

class PalmApiService {
  /// Default backend URL (use http://10.0.2.2:8000 for Android Emulator or http://localhost:8000 for Web/Desktop)
  String baseUrl;

  PalmApiService({this.baseUrl = 'http://localhost:8000'});

  Future<Map<String, dynamic>> getConfig() async {
    final res = await http.get(Uri.parse('$baseUrl/api/config'));
    return jsonDecode(res.body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> updateApiKey({
    required String provider,
    String? geminiKey,
    String? geminiModel,
    String? openaiKey,
  }) async {
    final res = await http.post(
      Uri.parse('$baseUrl/api/config'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'provider': provider,
        'gemini_api_key': geminiKey,
        'gemini_model': geminiModel,
        'openai_api_key': openaiKey,
      }),
    );
    return jsonDecode(res.body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> analyzeDualPalms({
    required Uint8List leftBytes,
    required String leftName,
    required Uint8List rightBytes,
    required String rightName,
    String language = 'bilingual',
  }) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/api/analyze-dual'));
    req.fields['language'] = language;
    req.files.add(http.MultipartFile.fromBytes('left_palm', leftBytes, filename: leftName));
    req.files.add(http.MultipartFile.fromBytes('right_palm', rightBytes, filename: rightName));

    final streamed = await req.send();
    final body = await streamed.stream.bytesToString();
    return jsonDecode(body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> sendChatMessage({
    required String sessionId,
    required String message,
    String language = 'bilingual',
    List<Map<String, String>> history = const [],
  }) async {
    final res = await http.post(
      Uri.parse('$baseUrl/api/chat'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'session_id': sessionId,
        'message': message,
        'language': language,
        'history': history,
      }),
    );
    return jsonDecode(res.body) as Map<String, dynamic>;
  }
}
