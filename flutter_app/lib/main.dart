import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'services/api_service.dart';

void main() {
  runApp(const PalmReaderAiApp());
}

class PalmReaderAiApp extends StatelessWidget {
  const PalmReaderAiApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Palm Reader AI: Mystic Vision',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark().copyWith(
        scaffoldBackgroundColor: const Color(0xFF070814),
        primaryColor: const Color(0xFF8B5CF6),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF8B5CF6),
          secondary: Color(0xFF22D3EE),
          surface: Color(0xFF12142B),
        ),
      ),
      home: const MainHomeShell(),
    );
  }
}

class MainHomeShell extends StatefulWidget {
  const MainHomeShell({super.key});

  @override
  State<MainHomeShell> createState() => _MainHomeShellState();
}

class _MainHomeShellState extends State<MainHomeShell> {
  final PalmApiService _api = PalmApiService();
  final ImagePicker _picker = ImagePicker();

  int _currentTab = 0;
  bool _isLoading = false;
  Uint8List? _leftBytes;
  Uint8List? _rightBytes;
  Map<String, dynamic>? _analysisData;
  String? _sessionId;
  final List<Map<String, String>> _chatHistory = [];
  final TextEditingController _chatCtrl = TextEditingController();

  Future<void> _pickPalmImage(bool isLeft, ImageSource source) async {
    final XFile? file = await _picker.pickImage(source: source, imageQuality: 92);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    setState(() {
      if (isLeft) {
        _leftBytes = bytes;
      } else {
        _rightBytes = bytes;
      }
    });
  }

  Future<void> _runDualAnalysis() async {
    if (_leftBytes == null || _rightBytes == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Please select both Left and Right palm photographs first.')),
      );
      return;
    }
    setState(() => _isLoading = true);
    try {
      final res = await _api.analyzeDualPalms(
        leftBytes: _leftBytes!,
        leftName: 'left_palm.jpg',
        rightBytes: _rightBytes!,
        rightName: 'right_palm.jpg',
      );
      setState(() {
        _isLoading = false;
        if (res['success'] == true) {
          _analysisData = res;
          _sessionId = res['session_id'] as String?;
          _currentTab = 1; // Jump to Neon Lines Analysis Tab
        }
      });
    } catch (e) {
      setState(() => _isLoading = false);
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Error: $e')));
      }
    }
  }

  Uint8List? _decodeDataUri(String? uri) {
    if (uri == null || !uri.contains(',')) return null;
    return base64Decode(uri.split(',')[1]);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFF0B0C1E),
        title: const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Palm Reader AI', style: TextStyle(fontWeight: FontWeight.bold, fontSize: 17)),
            Text(
              'Mystic Palm & Destiny Guide',
              style: TextStyle(fontSize: 11, color: Colors.cyanAccent),
            ),
          ],
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.vpn_key_rounded, color: Colors.amberAccent),
            onPressed: _showApiKeyDialog,
            tooltip: 'Configure Gemini / OpenAI API Key',
          ),
        ],
      ),
      body: Column(
        children: [
          Expanded(
            child: _isLoading
                ? _buildScanningProgressView()
                : IndexedStack(
                    index: _currentTab,
                    children: [
                      _buildScannerTab(),
                      _buildAnalysisTab(),
                      _buildDipTab(),
                      _buildReportTab(),
                      _buildChatTab(),
                    ],
                  ),
          ),
        ],
      ),
      bottomNavigationBar: BottomNavigationBar(
        currentIndex: _currentTab,
        onTap: (idx) => setState(() => _currentTab = idx),
        type: BottomNavigationBarType.fixed,
        backgroundColor: const Color(0xFF0A0B19),
        selectedItemColor: const Color(0xFF22D3EE),
        unselectedItemColor: Colors.white54,
        items: const [
          BottomNavigationBarItem(icon: Icon(Icons.pan_tool_alt_rounded), label: 'Scanner'),
          BottomNavigationBarItem(icon: Icon(Icons.auto_awesome), label: 'Lines AI'),
          BottomNavigationBarItem(icon: Icon(Icons.science_rounded), label: 'DIP Lab'),
          BottomNavigationBarItem(icon: Icon(Icons.menu_book_rounded), label: 'Reading'),
          BottomNavigationBarItem(icon: Icon(Icons.chat_bubble_outline_rounded), label: 'Chatbot'),
        ],
      ),
    );
  }

  Widget _buildScanningProgressView() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(28.0),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const CircularProgressIndicator(color: Color(0xFF28F582)),
            const SizedBox(height: 20),
            const Text(
              'Scanning Both Palms with AI Vision...',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 24),
            _buildScanBarRow('Palm Shape & Contour', 0.92),
            const SizedBox(height: 12),
            _buildScanBarRow('Finger Proportions', 0.88),
            const SizedBox(height: 12),
            _buildScanBarRow('Palm Print & 4 Major Lines', 0.95),
          ],
        ),
      ),
    );
  }

  Widget _buildScanBarRow(String title, double progress) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(title, style: const TextStyle(fontSize: 13, color: Colors.white70)),
        const SizedBox(height: 6),
        LinearProgressIndicator(
          value: progress,
          minHeight: 8,
          backgroundColor: Colors.white12,
          color: const Color(0xFF22D3EE),
        ),
      ],
    );
  }

  Widget _buildScannerTab() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Row(
          children: [
            Expanded(child: _buildPalmCard('Left Palm (වම් අත්ල)', _leftBytes, true)),
            const SizedBox(width: 12),
            Expanded(child: _buildPalmCard('Right Palm (දකුණු අත්ල)', _rightBytes, false)),
          ],
        ),
        const SizedBox(height: 20),
        ElevatedButton.icon(
          style: ElevatedButton.styleFrom(
            backgroundColor: const Color(0xFF7C3AED),
            padding: const EdgeInsets.symmetric(vertical: 16),
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
          ),
          onPressed: _runDualAnalysis,
          icon: const Icon(Icons.auto_fix_high, color: Colors.white),
          label: const Text(
            'Analyze Both Palms & Generate AI Reading',
            style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold, color: Colors.white),
          ),
        ),
      ],
    );
  }

  Widget _buildPalmCard(String label, Uint8List? bytes, bool isLeft) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFF12142B),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFF8B5CF6).withOpacity(0.35)),
      ),
      child: Column(
        children: [
          Text(label, style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 13)),
          const SizedBox(height: 10),
          Container(
            height: 170,
            width: double.infinity,
            decoration: BoxDecoration(
              color: const Color(0xFF090B1A),
              borderRadius: BorderRadius.circular(12),
            ),
            child: bytes != null
                ? ClipRRect(
                    borderRadius: BorderRadius.circular(12),
                    child: Image.memory(bytes, fit: BoxFit.cover),
                  )
                : const Icon(Icons.back_hand_outlined, size: 56, color: Colors.white38),
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(
                child: OutlinedButton(
                  onPressed: () => _pickPalmImage(isLeft, ImageSource.camera),
                  child: const Text('Camera', style: TextStyle(fontSize: 11)),
                ),
              ),
              const SizedBox(width: 6),
              Expanded(
                child: OutlinedButton(
                  onPressed: () => _pickPalmImage(isLeft, ImageSource.gallery),
                  child: const Text('Gallery', style: TextStyle(fontSize: 11)),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildAnalysisTab() {
    if (_analysisData == null) {
      return const Center(child: Text('Upload and analyze both palms first.'));
    }
    final leftFeat = _analysisData!['left_features'] as Map<String, dynamic>?;
    final imgBytes = _decodeDataUri(leftFeat?['annotated_mystic_b64'] as String?);
    final lines = (leftFeat?['lines'] as Map<String, dynamic>?) ?? {};

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        if (imgBytes != null)
          ClipRRect(
            borderRadius: BorderRadius.circular(18),
            child: Image.memory(imgBytes),
          ),
        const SizedBox(height: 14),
        ...lines.entries.map((entry) {
          final l = entry.value as Map<String, dynamic>;
          return Card(
            color: const Color(0xFF12142B),
            margin: const EdgeInsets.only(bottom: 10),
            child: ListTile(
              title: Text('${l['name_en']} (${l['confidence_pct']}%)'),
              subtitle: Text('${l['observation_summary_en']}'),
            ),
          );
        }),
      ],
    );
  }

  Widget _buildDipTab() {
    if (_analysisData == null) {
      return const Center(child: Text('Run dual-palm analysis to inspect the 6 OpenCV stages.'));
    }
    final stages = (_analysisData!['left_dip']?['stages'] as List<dynamic>?) ?? [];
    return GridView.builder(
      padding: const EdgeInsets.all(14),
      gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
        crossAxisCount: 2,
        childAspectRatio: 0.72,
        crossAxisSpacing: 10,
        mainAxisSpacing: 10,
      ),
      itemCount: stages.length,
      itemBuilder: (ctx, i) {
        final st = stages[i] as Map<String, dynamic>;
        final img = _decodeDataUri(st['image_b64'] as String?);
        return Card(
          color: const Color(0xFF12142B),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (img != null) Expanded(child: Image.memory(img, fit: BoxFit.cover, width: double.infinity)),
              Padding(
                padding: const EdgeInsets.all(8.0),
                child: Text(
                  '${st['step']}: ${st['title_en']}',
                  style: const TextStyle(fontSize: 12, fontWeight: FontWeight.bold),
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildReportTab() {
    final report = _analysisData?['report'] as Map<String, dynamic>?;
    if (report == null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24.0),
          child: Text(_analysisData?['llm_error']?.toString() ?? 'Configure API Key to generate report.'),
        ),
      );
    }
    final sections = (report['sections'] as Map<String, dynamic>?) ?? {};
    return ListView(
      padding: const EdgeInsets.all(16),
      children: sections.entries.map((e) {
        return Card(
          color: const Color(0xFF12142B),
          margin: const EdgeInsets.only(bottom: 12),
          child: Padding(
            padding: const EdgeInsets.all(14.0),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(e.key.toUpperCase(), style: const TextStyle(fontWeight: FontWeight.bold, color: Colors.cyanAccent)),
                const SizedBox(height: 8),
                Text(e.value.toString()),
              ],
            ),
          ),
        );
      }).toList(),
    );
  }

  Widget _buildChatTab() {
    return Column(
      children: [
        Expanded(
          child: ListView.builder(
            padding: const EdgeInsets.all(14),
            itemCount: _chatHistory.length,
            itemBuilder: (ctx, i) {
              final turn = _chatHistory[i];
              final isUser = turn['role'] == 'user';
              return Align(
                alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
                child: Container(
                  margin: const EdgeInsets.symmetric(vertical: 5),
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: isUser ? const Color(0xFF7C3AED) : const Color(0xFF1E2244),
                    borderRadius: BorderRadius.circular(14),
                  ),
                  child: Text(turn['content'] ?? ''),
                ),
              );
            },
          ),
        ),
        Padding(
          padding: const EdgeInsets.all(10.0),
          child: Row(
            children: [
              Expanded(
                child: TextField(
                  controller: _chatCtrl,
                  decoration: const InputDecoration(hintText: 'Ask about your palm lines...'),
                ),
              ),
              IconButton(
                icon: const Icon(Icons.send, color: Colors.cyanAccent),
                onPressed: () async {
                  if (_sessionId == null || _chatCtrl.text.trim().isEmpty) return;
                  final q = _chatCtrl.text.trim();
                  _chatCtrl.clear();
                  setState(() => _chatHistory.add({'role': 'user', 'content': q}));
                  final res = await _api.sendChatMessage(
                    sessionId: _sessionId!,
                    message: q,
                    history: _chatHistory,
                  );
                  setState(() {
                    _chatHistory.add({
                      'role': 'assistant',
                      'content': (res['reply'] ?? res['error'] ?? '').toString(),
                    });
                  });
                },
              ),
            ],
          ),
        ),
      ],
    );
  }

  void _showApiKeyDialog() {
    final gemCtrl = TextEditingController();
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: const Color(0xFF12152E),
        title: const Text('Configure Gemini API Key'),
        content: TextField(
          controller: gemCtrl,
          decoration: const InputDecoration(hintText: 'AIzaSy...'),
          obscureText: true,
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
          ElevatedButton(
            onPressed: () async {
              await _api.updateApiKey(provider: 'gemini', geminiKey: gemCtrl.text.trim());
              if (ctx.mounted) Navigator.pop(ctx);
            },
            child: const Text('Save Key'),
          ),
        ],
      ),
    );
  }
}
