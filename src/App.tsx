/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI, Modality, LiveServerMessage } from "@google/genai";
import { 
  Mic, MicOff, Send, History, Sparkles, Languages, 
  Settings, Volume2, VolumeX, Trash2, ChevronRight,
  MessageSquare, FileText
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import Markdown from 'react-markdown';
import { float32ToInt16, arrayBufferToBase64, base64ToArrayBuffer } from './lib/audio-utils';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

interface Message {
  id: string;
  role: 'user' | 'model';
  content: string;
  type: 'text' | 'voice';
  timestamp: Date;
}

interface Summary {
  id: string;
  title: string;
  content: string;
  timestamp: Date;
}

const SUPPORTED_LANGUAGES = [
  { code: 'zh-CN', name: '中文 (Chinese)' },
  { code: 'en-US', name: 'English' },
  { code: 'ja-JP', name: '日本語 (Japanese)' },
  { code: 'ko-KR', name: '한국어 (Korean)' },
  { code: 'fr-FR', name: 'Français (French)' },
  { code: 'de-DE', name: 'Deutsch (German)' },
];

export default function App() {
  // State
  const [isConnecting, setIsConnecting] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [summaries, setSummaries] = useState<Summary[]>([]);
  const [inputText, setInputText] = useState('');
  const [targetLanguage, setTargetLanguage] = useState('zh-CN');
  const [isMuted, setIsMuted] = useState(false);
  const [isSummarizing, setIsSummarizing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [volume, setVolume] = useState(1.0);
  const [useFallbackMode, setUseFallbackMode] = useState(() => {
    return sessionStorage.getItem('gemini_voice_fallback') === 'true';
  });
  const [isFeedbackMode, setIsFeedbackMode] = useState(false);
  const [feedbackBuffer, setFeedbackBuffer] = useState<string[]>([]);
  const feedbackTimerRef = useRef<NodeJS.Timeout | null>(null);
  const lastActiveTimeRef = useRef<number>(Date.now());
  const [silenceProgress, setSilenceProgress] = useState(0);
  const visualizerRef = useRef<HTMLDivElement>(null);
  const lastMessageIdRef = useRef<string | null>(null);
  const lastMessageRoleRef = useRef<'user' | 'model' | null>(null);

  // Refs for Audio
  const audioContextRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const sessionRef = useRef<any>(null);
  const recognitionRef = useRef<any>(null);
  const audioQueueRef = useRef<Int16Array[]>([]);
  const isPlayingRef = useRef(false);
  const currentAudioSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const historyEndRef = useRef<HTMLDivElement>(null);

  // Initialize AI
  const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });

  // Restart session if language changes during active connection
  useEffect(() => {
    if (isConnected) {
      stopSession();
      startSession();
    }
  }, [targetLanguage]);

  // Scroll to bottom of history
  useEffect(() => {
    historyEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Handle Audio Playback
  const playNextInQueue = useCallback(async () => {
    if (audioQueueRef.current.length === 0 || isPlayingRef.current || isMuted) {
      if (audioQueueRef.current.length === 0) isPlayingRef.current = false;
      return;
    }

    isPlayingRef.current = true;
    const audioContext = audioContextRef.current;
    if (!audioContext) return;

    const pcmData = audioQueueRef.current.shift()!;
    const float32Data = new Float32Array(pcmData.length);
    for (let i = 0; i < pcmData.length; i++) {
      float32Data[i] = pcmData[i] / 32768.0;
    }

    const audioBuffer = audioContext.createBuffer(1, float32Data.length, 24000);
    audioBuffer.getChannelData(0).set(float32Data);

    const source = audioContext.createBufferSource();
    const gainNode = audioContext.createGain();
    
    gainNode.gain.value = volume;
    source.buffer = audioBuffer;
    
    source.connect(gainNode);
    gainNode.connect(audioContext.destination);
    
    source.onended = () => {
      currentAudioSourceRef.current = null;
      isPlayingRef.current = false;
      playNextInQueue();
    };
    currentAudioSourceRef.current = source;
    source.start();
  }, [isMuted, volume]);

  // Silence Detection for Feedback Mode
  useEffect(() => {
    const interval = setInterval(() => {
      if (isFeedbackMode && isConnected && isRecording && !isSummarizing && feedbackBuffer.length > 0 && !isPlayingRef.current) {
        const now = Date.now();
        const elapsed = now - lastActiveTimeRef.current;
        const progress = Math.min((elapsed / 4000) * 100, 100);
        setSilenceProgress(progress);

        if (elapsed > 4000) {
          getOverallFeedback();
        }
      } else {
        setSilenceProgress(0);
      }
    }, 100);
    return () => clearInterval(interval);
  }, [isFeedbackMode, isConnected, isRecording, isSummarizing, feedbackBuffer.length]);

  // Summarize Conversation
  const generateSummary = async (newMessages: Message[]) => {
    if (newMessages.length < 2 || isSummarizing) return;
    setIsSummarizing(true);
    try {
      const historyStr = newMessages.map(m => `${m.role}: ${m.content}`).join('\n');
      const response = await ai.models.generateContent({
        model: "gemini-3-flash-preview",
        contents: `Please summarize the following conversation and provide key takeaways. Use ${targetLanguage} for the summary.\n\n${historyStr}`,
        config: {
          systemInstruction: "You are a helpful assistant that summarizes conversations concisely.",
        }
      });

      const summaryContent = response.text || "No summary generated.";
      setSummaries(prev => [
        {
          id: Date.now().toString(),
          title: `Summary ${new Date().toLocaleTimeString()}`,
          content: summaryContent,
          timestamp: new Date(),
        },
        ...prev,
      ]);
    } catch (err) {
      console.error("Summary error:", err);
    } finally {
      setIsSummarizing(false);
    }
  };

  const isRegionError = (err: any) => {
    const errStr = String(err).toLowerCase();
    const errMsg = err.message?.toLowerCase() || "";
    return (
      errStr.includes("region not supported") || 
      errMsg.includes("region not supported") ||
      errStr.includes("location not supported") ||
      errMsg.includes("location not supported") ||
      errStr.includes("not available in your country") ||
      errMsg.includes("not available in your country")
    );
  };

  // Start Live Session
  const startSession = async () => {
    if (isConnected) return;
    setIsConnecting(true);
    setError(null);

    try {
      // 1. Request Microphone Permission First
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      // 2. Setup Audio Context
      if (!audioContextRef.current) {
        audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
      }
      
      if (audioContextRef.current.state === 'suspended') {
        await audioContextRef.current.resume();
      }

      // If we already know we're in fallback mode, skip Live API connection
      if (useFallbackMode) {
        setIsConnected(true);
        setIsConnecting(false);
        setupAudioProcessing(stream);
        return;
      }

      const session = await ai.live.connect({
        model: "gemini-2.5-flash-native-audio-preview-09-2025",
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: "Zephyr" } },
          },
          outputAudioTranscription: {},
          inputAudioTranscription: {},
          systemInstruction: `You are a helpful AI assistant. You can understand many languages. Please respond in ${targetLanguage}. Keep your responses conversational and concise.`,
        },
        callbacks: {
          onopen: () => {
            setIsConnected(true);
            setIsConnecting(false);
            setUseFallbackMode(false);
            sessionStorage.setItem('gemini_voice_fallback', 'false');
            setError(null);
            setupAudioProcessing(stream);
          },
          onmessage: async (message: LiveServerMessage) => {
            console.log("Live API Message:", message);
            
            // Handle Audio Output
            const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
            if (base64Audio) {
              const arrayBuffer = base64ToArrayBuffer(base64Audio);
              audioQueueRef.current.push(new Int16Array(arrayBuffer));
              playNextInQueue();
            }

            // Handle Transcriptions
            const modelText = (message as any).serverContent?.modelTurn?.parts?.[0]?.text;
            const userText = (message as any).serverContent?.userTurn?.parts?.[0]?.text || (message as any).inputTranscription?.text;
            
            if (modelText || userText) {
              const role = modelText ? 'model' : 'user';
              const content = modelText || userText;

              if (userText && isFeedbackMode) {
                setFeedbackBuffer(prev => [...prev, userText]);
                lastActiveTimeRef.current = Date.now();
              }

              setMessages(prev => {
                const lastMsg = prev[prev.length - 1];
                if (lastMsg && lastMsg.role === role && (Date.now() - lastMsg.timestamp.getTime() < 5000)) {
                  // Merge with last message if same role and within 5 seconds
                  const updated = [...prev];
                  updated[updated.length - 1] = {
                    ...lastMsg,
                    content: lastMsg.content + " " + content,
                    timestamp: new Date()
                  };
                  return updated;
                } else {
                  return [
                    ...prev,
                    {
                      id: `${role}-${Date.now()}-${Math.random()}`,
                      role,
                      content,
                      type: 'voice',
                      timestamp: new Date(),
                    }
                  ];
                }
              });
            }

            // Handle Interruption
            if (message.serverContent?.interrupted) {
              audioQueueRef.current = [];
              isPlayingRef.current = false;
            }
          },
          onclose: () => {
            setIsConnected(false);
            stopRecording();
          },
          onerror: (err) => {
            console.error("Live API Error:", err);
            
            if (isRegionError(err)) {
              setUseFallbackMode(true);
              sessionStorage.setItem('gemini_voice_fallback', 'true');
              setError("Live Voice API is not supported in your region. Switching to Standard Voice Mode...");
              setIsConnected(true);
              setIsConnecting(false);
              if (streamRef.current) {
                setupAudioProcessing(streamRef.current);
              }
              // Clear the error message after 5 seconds
              setTimeout(() => setError(null), 5000);
            } else {
              setError("Connection error. Please try again.");
              setIsConnected(false);
              setIsConnecting(false);
              stopRecording();
            }
          }
        }
      });

      sessionRef.current = session;
    } catch (err: any) {
      console.error("Failed to start session:", err);

      if (isRegionError(err)) {
        setUseFallbackMode(true);
        sessionStorage.setItem('gemini_voice_fallback', 'true');
        setError("Live Voice API is not supported in your region. Switching to Standard Voice Mode...");
        setIsConnected(true);
        setIsConnecting(false);
        if (streamRef.current) {
          setupAudioProcessing(streamRef.current);
        }
        setTimeout(() => setError(null), 5000);
      } else {
        setError(err.message || "Could not access microphone. Please ensure you have granted permission.");
        setIsConnecting(false);
        stopRecording();
      }
    }
  };

  const stopSession = () => {
    if (sessionRef.current) {
      sessionRef.current.close();
      sessionRef.current = null;
    }
    setIsConnected(false);
    stopRecording();
    // Trigger summary on stop
    if (messages.length > 0) {
      generateSummary(messages);
    }
  };

  const setupAudioProcessing = (stream: MediaStream) => {
    try {
      const audioContext = audioContextRef.current!;
      const source = audioContext.createMediaStreamSource(stream);
      sourceRef.current = source;

      // Add Analyser for volume meter
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 256;
      const bufferLength = analyser.frequencyBinCount;
      const dataArray = new Uint8Array(bufferLength);
      
      const updateMeter = () => {
        if (!streamRef.current) return;
        analyser.getByteFrequencyData(dataArray);
        let sum = 0;
        for (let i = 0; i < bufferLength; i++) {
          sum += dataArray[i];
        }
        const average = sum / bufferLength;
        
        // Direct DOM update for visualizer to avoid re-renders
        if (visualizerRef.current) {
          const bars = visualizerRef.current.children;
          for (let i = 0; i < bars.length; i++) {
            const bar = bars[i] as HTMLElement;
            const height = Math.max(4, (average * (1 + Math.sin(Date.now() / 200 + i))) / 2);
            bar.style.height = `${height}px`;
            bar.style.opacity = `${0.3 + (average / 100)}`;
          }
        }

        // Interrupt AI if user starts speaking loudly
        if (average > 30 && isPlayingRef.current) {
          audioQueueRef.current = [];
          isPlayingRef.current = false;
          if (currentAudioSourceRef.current) {
            try {
              currentAudioSourceRef.current.stop();
              currentAudioSourceRef.current = null;
            } catch (e) {}
          }
        }

        if (average > 15) {
          lastActiveTimeRef.current = Date.now();
        }

        requestAnimationFrame(updateMeter);
      };
      updateMeter();

      if (useFallbackMode) {
        // Setup Web Speech API for fallback
        const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
        if (SpeechRecognition) {
          const recognition = new SpeechRecognition();
          recognition.continuous = true;
          recognition.interimResults = true;
          recognition.lang = targetLanguage;

          recognition.onresult = (event: any) => {
            const last = event.results.length - 1;
            const text = event.results[last][0].transcript;
            if (event.results[last].isFinal) {
              handleSendTextFromVoice(text);
            }
          };

          recognition.onerror = (err: any) => {
            console.error("Speech Recognition Error:", err);
          };

          recognition.onend = () => {
            if (isConnected && useFallbackMode && isRecording) {
              try {
                recognition.start();
              } catch (e) {
                console.error("Failed to restart recognition:", e);
              }
            }
          };

          recognition.start();
          recognitionRef.current = recognition;
        }
      } else {
        const processor = audioContext.createScriptProcessor(4096, 1, 1);
        processorRef.current = processor;

        processor.onaudioprocess = (e) => {
          if (sessionRef.current && isConnected) {
            const inputData = e.inputBuffer.getChannelData(0);
            const int16Data = float32ToInt16(inputData);
            const base64Data = arrayBufferToBase64(int16Data.buffer);
            
            sessionRef.current.sendRealtimeInput({
              media: { data: base64Data, mimeType: 'audio/pcm;rate=24000' }
            });
          }
        };

        processor.connect(audioContext.destination);
        analyser.connect(processor);
      }

      source.connect(analyser);
      setIsRecording(true);
    } catch (err: any) {
      console.error("Audio processing setup failed:", err);
      setError("Audio processing failed. Please refresh and try again.");
    }
  };

  const handleSendTextFromVoice = async (text: string) => {
    if (!text.trim()) return;

    const userMsg: Message = {
      id: `user-voice-${Date.now()}`,
      role: 'user',
      content: text,
      type: 'voice',
      timestamp: new Date(),
    };

    setMessages(prev => {
      const lastMsg = prev[prev.length - 1];
      if (lastMsg && lastMsg.role === 'user' && (Date.now() - lastMsg.timestamp.getTime() < 5000)) {
        const updated = [...prev];
        updated[updated.length - 1] = {
          ...lastMsg,
          content: lastMsg.content + " " + text,
          timestamp: new Date()
        };
        return updated;
      }
      return [...prev, userMsg];
    });

    if (isFeedbackMode) {
      setFeedbackBuffer(prev => [...prev, text]);
      lastActiveTimeRef.current = Date.now(); // Reset activity on new text
      return;
    }

    try {
      const response = await ai.models.generateContent({
        model: "gemini-3-flash-preview",
        contents: text,
        config: {
          systemInstruction: `Respond in ${targetLanguage}. Keep it conversational.`,
        }
      });
      const modelText = response.text || "...";
      const modelMsg: Message = {
        id: `model-voice-${Date.now()}`,
        role: 'model',
        content: modelText,
        type: 'voice',
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, modelMsg]);
      generateSummary([...messages, userMsg, modelMsg]);
      synthesizeSpeech(modelText);
    } catch (err) {
      console.error("Fallback voice error:", err);
    }
  };

  const stopRecording = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (sourceRef.current) {
      sourceRef.current.disconnect();
      sourceRef.current = null;
    }
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }
    setIsRecording(false);
  };

  const handleSendText = async () => {
    if (!inputText.trim()) return;

    const userMsg: Message = {
      id: `user-text-${Date.now()}`,
      role: 'user',
      content: inputText,
      type: 'text',
      timestamp: new Date(),
    };

    setMessages(prev => [...prev, userMsg]);
    const currentInput = inputText;
    setInputText('');

    if (isFeedbackMode) {
      setFeedbackBuffer(prev => [...prev, currentInput]);
      return;
    }

    if (isConnected && sessionRef.current && !useFallbackMode) {
      sessionRef.current.sendRealtimeInput({
        text: currentInput
      });
    } else {
      // Fallback or Standard Chat
      try {
        const response = await ai.models.generateContent({
          model: "gemini-3-flash-preview",
          contents: currentInput,
          config: {
            systemInstruction: `Respond in ${targetLanguage}. Keep it conversational.`,
          }
        });
        const modelText = response.text || "...";
        const modelMsg: Message = {
          id: `model-text-${Date.now()}`,
          role: 'model',
          content: modelText,
          type: 'text',
          timestamp: new Date(),
        };
        setMessages(prev => [...prev, modelMsg]);
        generateSummary([...messages, userMsg, modelMsg]);

        // If in fallback mode, synthesize the response
        if (useFallbackMode) {
          synthesizeSpeech(modelText);
        }
      } catch (err) {
        console.error("Chat error:", err);
      }
    }
  };

  const synthesizeSpeech = async (text: string, retryCount = 0) => {
    if (!text || text.trim().length === 0) return;

    // Clean text for TTS: remove markdown, extra spaces, etc.
    const cleanText = text
      .replace(/[*_#`~>]/g, '') // Remove markdown symbols
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1') // Remove links but keep text
      .replace(/\s+/g, ' ') // Normalize whitespace
      .trim();

    if (cleanText.length === 0) return;

    // Truncate if too long (TTS models often have limits)
    const truncatedText = cleanText.slice(0, 1000);

    try {
      const response = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: [{ parts: [{ text: truncatedText }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { 
              prebuiltVoiceConfig: { 
                voiceName: 'Zephyr' // 'Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'
              } 
            },
          },
        },
      });

      const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (base64Audio) {
        const arrayBuffer = base64ToArrayBuffer(base64Audio);
        audioQueueRef.current.push(new Int16Array(arrayBuffer));
        playNextInQueue();
      } else {
        console.warn("TTS: No audio data in response");
      }
    } catch (err: any) {
      console.error(`TTS error (attempt ${retryCount + 1}):`, err);
      
      // Retry once if it's a 500 error or similar
      if (retryCount < 1 && (err.message?.includes('500') || err.status === 500)) {
        console.log("Retrying TTS...");
        setTimeout(() => synthesizeSpeech(text, retryCount + 1), 1000);
      }
    }
  };

  const getOverallFeedback = async () => {
    // Clear any pending timer
    if (feedbackTimerRef.current) {
      clearTimeout(feedbackTimerRef.current);
      feedbackTimerRef.current = null;
    }

    if (feedbackBuffer.length === 0) return;
    
    const combinedText = feedbackBuffer.join('\n');
    setIsSummarizing(true);
    
    try {
      const response = await ai.models.generateContent({
        model: "gemini-3-flash-preview",
        contents: combinedText,
        config: {
          systemInstruction: `You are a helpful coach. Analyze the user's input and provide overall feedback, suggestions, and insights in ${targetLanguage}. Be encouraging and constructive. Focus on the content and clarity of their speech.`,
        }
      });

      const feedbackText = response.text || "I couldn't generate feedback at this time.";
      const modelMsg: Message = {
        id: `feedback-${Date.now()}`,
        role: 'model',
        content: feedbackText,
        type: 'text',
        timestamp: new Date(),
      };
      
      setMessages(prev => [...prev, modelMsg]);
      setFeedbackBuffer([]);
      synthesizeSpeech(feedbackText);
    } catch (err) {
      console.error("Feedback error:", err);
    } finally {
      setIsSummarizing(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#020202] text-white font-sans selection:bg-emerald-500/30 relative overflow-hidden">
      {/* Atmospheric Background - Mesh Gradient Style */}
      <div className="fixed inset-0 z-0 pointer-events-none">
        <div className="absolute top-[-20%] left-[-10%] w-[60%] h-[60%] rounded-full bg-emerald-600/10 blur-[150px] animate-pulse" />
        <div className="absolute bottom-[-20%] right-[-10%] w-[60%] h-[60%] rounded-full bg-cyan-600/10 blur-[150px] animate-pulse" style={{ animationDelay: '3s' }} />
        <div className="absolute top-[30%] right-[20%] w-[40%] h-[40%] rounded-full bg-indigo-600/5 blur-[120px]" />
        <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-[0.15] mix-blend-overlay" />
      </div>

      {/* Header - Refined & Minimal */}
      <header className="h-20 border-b border-white/5 flex items-center justify-between px-8 bg-black/10 backdrop-blur-3xl sticky top-0 z-50">
        <div className="flex items-center gap-4">
          <motion.div 
            whileHover={{ rotate: 12, scale: 1.1 }}
            className="w-10 h-10 bg-gradient-to-br from-emerald-400 to-cyan-600 rounded-2xl flex items-center justify-center shadow-2xl shadow-emerald-500/40"
          >
            <Sparkles className="w-6 h-6 text-white" />
          </motion.div>
          <div>
            <h1 className="text-xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-white via-white to-white/40">
              Gemini Voice
            </h1>
            <div className="flex items-center gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.8)]" />
              <span className="text-[9px] font-black text-emerald-500/60 uppercase tracking-[0.3em]">Neural Link Active</span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-8">
          {/* Feedback Mode Toggle - More Aesthetic */}
          <div className="flex items-center gap-4 bg-white/[0.03] rounded-2xl px-5 py-2 border border-white/5 hover:border-white/10 transition-colors">
            <div className="flex flex-col items-end">
              <span className="text-[9px] font-black text-white/30 uppercase tracking-[0.2em]">Mode</span>
              <span className="text-[10px] font-bold text-white/60">{isFeedbackMode ? 'Coaching' : 'Real-time'}</span>
            </div>
            <button 
              onClick={() => {
                setIsFeedbackMode(!isFeedbackMode);
                if (!isFeedbackMode) setFeedbackBuffer([]);
              }}
              className={cn(
                "w-12 h-6 rounded-full relative transition-all duration-500 p-1",
                isFeedbackMode ? "bg-emerald-500 shadow-[0_0_15px_rgba(16,185,129,0.3)]" : "bg-white/10"
              )}
            >
              <motion.div 
                animate={{ x: isFeedbackMode ? 24 : 0 }}
                className="w-4 h-4 bg-white rounded-full shadow-lg"
              />
            </button>
          </div>

          <div className="flex items-center gap-3 bg-white/[0.03] rounded-2xl px-4 py-2 border border-white/5">
            <Languages className="w-4 h-4 text-emerald-400/60" />
            <select 
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value)}
              className="bg-transparent text-xs font-bold focus:outline-none cursor-pointer text-white/60 hover:text-white transition-colors"
            >
              {SUPPORTED_LANGUAGES.map(lang => (
                <option key={lang.code} value={lang.code} className="bg-[#0A0A0A]">
                  {lang.name}
                </option>
              ))}
            </select>
          </div>
          
          <div className="flex items-center gap-3 bg-white/[0.03] rounded-2xl px-4 py-2 border border-white/5 group">
            <Volume2 className="w-4 h-4 text-white/20 group-hover:text-emerald-400 transition-colors" />
            <input 
              type="range" 
              min="0" 
              max="1" 
              step="0.01" 
              value={volume} 
              onChange={(e) => setVolume(parseFloat(e.target.value))}
              className="w-24 h-1 bg-white/10 rounded-full appearance-none cursor-pointer accent-emerald-500"
            />
          </div>
          
          <button 
            onClick={() => setIsMuted(!isMuted)}
            className={cn(
              "p-2.5 rounded-xl transition-all border",
              isMuted ? "bg-red-500/10 text-red-400 border-red-500/20" : "bg-white/[0.03] text-white/40 border-white/5 hover:text-white hover:border-white/10"
            )}
          >
            {isMuted ? <VolumeX className="w-5 h-5" /> : <Volume2 className="w-5 h-5" />}
          </button>
        </div>
      </header>

      <main className="flex h-[calc(100vh-80px)] overflow-hidden relative z-10">
        {/* Left: Interaction Area - Split Layout Style */}
        <div className="flex-1 flex flex-col relative border-r border-white/5 bg-gradient-to-b from-transparent to-black/20">
          {/* Voice Visualizer Area */}
          <div className="flex-1 flex flex-col items-center justify-center p-12 space-y-16">
            <div className="relative group">
              {/* Outer Glows */}
              <div className={cn(
                "absolute inset-0 blur-[120px] rounded-full transition-all duration-1000",
                isConnected ? "bg-emerald-500/20 opacity-100" : "bg-white/5 opacity-0"
              )} />
              
              <AnimatePresence mode="wait">
                {isConnected ? (
                  <motion.div 
                    key="active"
                    initial={{ scale: 0.9, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    exit={{ scale: 0.9, opacity: 0 }}
                    className="relative z-10"
                  >
                    <div className="w-80 h-80 rounded-[48px] border border-white/10 flex items-center justify-center bg-white/[0.02] backdrop-blur-3xl shadow-[0_32px_64px_-12px_rgba(0,0,0,0.5)] overflow-hidden">
                      {/* Animated Border */}
                      <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/20 via-transparent to-cyan-500/20 opacity-50" />
                      
                      <div 
                        className="absolute inset-4 border border-emerald-500/10 rounded-[40px]" 
                      />
                      
                      <div className="w-64 h-64 rounded-[32px] border border-white/5 flex items-center justify-center bg-black/40 backdrop-blur-md relative overflow-hidden">
                        <div 
                          ref={visualizerRef}
                          className="flex items-end gap-2 h-24"
                        >
                          {[...Array(16)].map((_, i) => (
                            <div
                              key={i}
                              className="w-2.5 bg-gradient-to-t from-emerald-500 via-emerald-400 to-cyan-300 rounded-full shadow-[0_0_20px_rgba(52,211,153,0.3)] transition-all duration-75"
                              style={{ height: '16px' }}
                            />
                          ))}
                        </div>
                      </div>
                    </div>
                  </motion.div>
                ) : (
                  <motion.div 
                    key="inactive"
                    initial={{ scale: 0.9, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    exit={{ scale: 0.9, opacity: 0 }}
                    className="w-80 h-80 rounded-[48px] border border-white/5 flex items-center justify-center bg-white/[0.01] backdrop-blur-2xl"
                  >
                    <div className="w-24 h-24 rounded-3xl bg-white/[0.03] border border-white/5 flex items-center justify-center">
                      <MicOff className="w-10 h-10 text-white/5" />
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            <div className="text-center space-y-8 max-w-lg">
              <div className="flex flex-col items-center gap-4">
                {useFallbackMode && isConnected && (
                  <div className="flex flex-col items-center gap-3">
                    <span className="px-4 py-1.5 bg-amber-500/10 text-amber-500 text-[10px] font-black uppercase tracking-[0.3em] rounded-full border border-amber-500/20 backdrop-blur-md">
                      Standard Mode
                    </span>
                    <button 
                      onClick={() => {
                        setUseFallbackMode(false);
                        sessionStorage.setItem('gemini_voice_fallback', 'false');
                        stopSession();
                        startSession();
                      }}
                      className="text-[10px] text-white/30 hover:text-white underline underline-offset-8 transition-all font-bold uppercase tracking-widest"
                    >
                      Switch to Live Link
                    </button>
                  </div>
                )}
                {!useFallbackMode && isConnected && (
                  <span className="px-4 py-1.5 bg-emerald-500/10 text-emerald-500 text-[10px] font-black uppercase tracking-[0.3em] rounded-full border border-emerald-500/20 backdrop-blur-md">
                    Live Link Active
                  </span>
                )}
              </div>

              <div className="space-y-4">
                <h2 className="text-5xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-b from-white to-white/40">
                  {isConnected ? (isSummarizing ? "Synthesizing..." : "Listening") : "Voice Interface"}
                </h2>
                <p className="text-white/30 text-base font-medium max-w-sm mx-auto leading-relaxed">
                  {isConnected 
                    ? (isFeedbackMode 
                        ? "Speak naturally. I'll analyze your speech automatically after you stop." 
                        : "Real-time interaction active. Speak to begin.")
                    : "Connect to the neural network to start your session."}
                </p>
              </div>
              
              <div className="flex flex-col gap-6">
                <button
                  onClick={isConnected ? stopSession : startSession}
                  disabled={isConnecting}
                  className={cn(
                    "px-12 py-5 rounded-[24px] font-black transition-all flex items-center gap-4 mx-auto text-xs uppercase tracking-[0.2em] relative overflow-hidden group",
                    isConnected 
                      ? "bg-white/5 text-white border border-white/10 hover:bg-red-500 hover:text-white hover:border-red-500"
                      : "bg-emerald-500 text-black hover:bg-emerald-400 shadow-[0_20px_40px_-12px_rgba(16,185,129,0.4)] active:scale-95"
                  )}
                >
                  {isConnecting ? (
                    <div className="w-5 h-5 border-2 border-black/30 border-t-black rounded-full animate-spin" />
                  ) : isConnected ? (
                    <>
                      <MicOff className="w-5 h-5" />
                      Disconnect
                    </>
                  ) : (
                    <>
                      <Mic className="w-5 h-5" />
                      Initialize Session
                    </>
                  )}
                </button>

                {isFeedbackMode && isConnected && feedbackBuffer.length > 0 && (
                  <div className="flex flex-col gap-4">
                    <div className="w-64 h-1.5 bg-white/5 rounded-full mx-auto overflow-hidden">
                      <motion.div 
                        animate={{ width: `${silenceProgress}%` }}
                        className="h-full bg-cyan-500 shadow-[0_0_10px_rgba(6,182,212,0.5)]"
                      />
                    </div>
                    <p className="text-[10px] text-cyan-500/60 font-black uppercase tracking-[0.2em] animate-pulse">
                      Analyzing Silence: {Math.round(silenceProgress)}%
                    </p>
                  </div>
                )}
              </div>

              {isRecording && (
                <div className="flex items-center justify-center gap-3 text-[9px] text-emerald-400/40 font-black uppercase tracking-[0.4em]">
                  <div className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" />
                  Signal Strength: Optimal
                </div>
              )}
            </div>
          </div>

          {/* Text Input Area - Refined */}
          <div className="p-10 bg-black/40 backdrop-blur-3xl border-t border-white/5">
            <div className="max-w-3xl mx-auto relative group">
              <div className="absolute -inset-1 bg-gradient-to-r from-emerald-500/20 to-cyan-500/20 rounded-[28px] blur-xl opacity-0 group-focus-within:opacity-100 transition duration-1000" />
              <input
                type="text"
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleSendText()}
                placeholder={isFeedbackMode ? "Buffer input for analysis..." : "Type a message..."}
                className="w-full bg-white/[0.02] border border-white/10 rounded-[24px] py-6 pl-10 pr-20 focus:outline-none focus:border-emerald-500/40 transition-all placeholder:text-white/10 text-xl relative z-10 font-medium"
              />
              <button 
                onClick={handleSendText}
                className="absolute right-5 top-1/2 -translate-y-1/2 p-4 bg-emerald-500 text-black rounded-2xl hover:bg-emerald-400 transition-all active:scale-90 z-20 shadow-2xl shadow-emerald-500/40"
              >
                <Send className="w-6 h-6" />
              </button>
            </div>
          </div>
        </div>

        {/* Right: History & Summaries - Bento Grid Style */}
        <div className="w-[450px] flex flex-col bg-black/60 backdrop-blur-3xl border-l border-white/5">
          <div className="p-8 border-b border-white/5 flex items-center justify-between bg-white/[0.01]">
            <div className="flex items-center gap-4">
              <div className="w-10 h-10 rounded-2xl bg-white/[0.03] border border-white/5 flex items-center justify-center">
                <History className="w-5 h-5 text-emerald-400/60" />
              </div>
              <div>
                <span className="text-[10px] font-black uppercase tracking-[0.3em] text-white/20 block">Activity</span>
                <span className="text-xs font-bold text-white/60">Session Stream</span>
              </div>
            </div>
            <button 
              onClick={() => { setMessages([]); setSummaries([]); setFeedbackBuffer([]); }}
              className="p-3 hover:bg-red-500/10 rounded-2xl text-white/10 hover:text-red-400 transition-all border border-transparent hover:border-red-500/20"
            >
              <Trash2 className="w-5 h-5" />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-8 space-y-10 custom-scrollbar">
            {/* Feedback Buffer - Bento Card */}
            {isFeedbackMode && feedbackBuffer.length > 0 && (
              <motion.div 
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="p-6 rounded-[32px] bg-cyan-500/[0.03] border border-cyan-500/20 relative overflow-hidden group"
              >
                <div className="absolute top-0 right-0 p-4">
                  <div className="w-2 h-2 rounded-full bg-cyan-500 animate-pulse shadow-[0_0_8px_rgba(6,182,212,1)]" />
                </div>
                <div className="space-y-4">
                  <div className="flex items-center gap-3">
                    <Sparkles className="w-4 h-4 text-cyan-400" />
                    <span className="text-[10px] font-black text-cyan-500 uppercase tracking-[0.2em]">Analysis Buffer</span>
                  </div>
                  <p className="text-sm text-white/40 leading-relaxed font-medium">
                    Accumulating insights. Silence for 3s to trigger neural processing.
                  </p>
                  <div className="flex gap-1">
                    {feedbackBuffer.map((_, i) => (
                      <div key={i} className="h-1 flex-1 bg-cyan-500/20 rounded-full" />
                    ))}
                  </div>
                </div>
              </motion.div>
            )}

            {/* Summaries - Bento Section */}
            {summaries.length > 0 && (
              <div className="space-y-6">
                <h3 className="text-[10px] font-black text-white/20 uppercase tracking-[0.4em] flex items-center gap-3 px-2">
                  <div className="w-1 h-1 rounded-full bg-emerald-500" />
                  Key Insights
                </h3>
                <div className="grid gap-4">
                  {summaries.map((summary) => (
                    <motion.div
                      layout
                      initial={{ opacity: 0, scale: 0.95 }}
                      animate={{ opacity: 1, scale: 1 }}
                      key={summary.id}
                      className="p-6 rounded-[28px] bg-white/[0.02] border border-white/5 hover:border-emerald-500/20 transition-all group"
                    >
                      <div className="flex items-center justify-between mb-4">
                        <span className="text-[10px] font-black text-emerald-400 uppercase tracking-[0.2em]">{summary.title}</span>
                        <span className="text-[10px] text-white/10 font-mono">{summary.timestamp.toLocaleTimeString()}</span>
                      </div>
                      <div className="text-sm text-white/50 leading-relaxed prose prose-invert prose-sm max-w-none group-hover:text-white/70 transition-colors">
                        <Markdown>{summary.content}</Markdown>
                      </div>
                    </motion.div>
                  ))}
                </div>
              </div>
            )}

            {/* Transcript - Bento Section */}
            <div className="space-y-6">
              <h3 className="text-[10px] font-black text-white/20 uppercase tracking-[0.4em] flex items-center gap-3 px-2">
                <div className="w-1 h-1 rounded-full bg-white/20" />
                Live Transcript
              </h3>
              {messages.length === 0 && (
                <div className="py-24 text-center space-y-6">
                  <div className="w-20 h-20 bg-white/[0.01] rounded-[32px] flex items-center justify-center mx-auto border border-white/5">
                    <MessageSquare className="w-8 h-8 text-white/5" />
                  </div>
                  <p className="text-[10px] text-white/10 uppercase tracking-[0.3em] font-black">No Signal Detected</p>
                </div>
              )}
              <div className="space-y-4">
                {messages.map((msg) => (
                  <motion.div
                    layout
                    initial={{ opacity: 0, x: 20 }}
                    animate={{ opacity: 1, x: 0 }}
                    key={msg.id}
                    className={cn(
                      "p-6 rounded-[28px] text-sm transition-all border",
                      msg.role === 'user' 
                        ? "bg-white/[0.01] border-white/5 ml-8" 
                        : "bg-emerald-500/[0.02] border-emerald-500/10 mr-8"
                    )}
                  >
                    <div className="flex items-center gap-3 mb-4">
                      <div className={cn(
                        "w-6 h-6 rounded-xl flex items-center justify-center",
                        msg.role === 'user' ? "bg-white/5" : "bg-emerald-500/20"
                      )}>
                        {msg.role === 'user' ? <ChevronRight className="w-3 h-3 text-white/40" /> : <Sparkles className="w-3 h-3 text-emerald-400" />}
                      </div>
                      <span className={cn(
                        "text-[9px] font-black uppercase tracking-[0.2em]",
                        msg.role === 'user' ? "text-white/20" : "text-emerald-400/60"
                      )}>
                        {msg.role === 'user' ? 'Operator' : 'Gemini Core'}
                      </span>
                      <span className="text-[9px] text-white/10 ml-auto font-mono">
                        {msg.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                    <div className={cn(
                      "leading-relaxed font-medium",
                      msg.role === 'user' ? "text-white/40" : "text-white/80"
                    )}>
                      <Markdown>{msg.content}</Markdown>
                    </div>
                  </motion.div>
                ))}
              </div>
              <div ref={historyEndRef} />
            </div>
          </div>
        </div>
      </main>

      <style dangerouslySetInnerHTML={{ __html: `
        .custom-scrollbar::-webkit-scrollbar {
          width: 4px;
        }
        .custom-scrollbar::-webkit-scrollbar-track {
          background: transparent;
        }
        .custom-scrollbar::-webkit-scrollbar-thumb {
          background: rgba(255, 255, 255, 0.03);
          border-radius: 10px;
        }
        .custom-scrollbar::-webkit-scrollbar-thumb:hover {
          background: rgba(255, 255, 255, 0.08);
        }
        
        .prose p { margin: 0.5em 0; }
        .prose ul { list-style: disc; padding-left: 1.5em; }
      `}} />
    </div>
  );
}
