import express from "express";
import path from "path";
import { GoogleGenAI } from "@google/genai";
import "dotenv/config";

const app = express();
const PORT = 3000;

// Increase JSON limit for base64 audio
app.use(express.json({ limit: "20mb" }));

// Shared Gemini client helper
let aiClient: GoogleGenAI | null = null;
function getGenAI() {
  // Use the new custom key name 'lexiumbilingue' as requested by the user
  const apiKey = (
    process.env.lexiumbilingue ||
    process.env.GEMINI_SERVICE_KEY || 
    process.env.GOOGLE_API_KEY || 
    process.env.API_KEY_GEMINI ||
    process.env.GEMINI_API_KEY ||
    process.env.NEXT_PUBLIC_GEMINI_API_KEY
  )?.trim();
  
  if (!apiKey) {
    const errorMsg = "A chave de API não foi detectada. Por favor, certifique-se de que você adicionou a Secret com o nome 'lexiumbilingue' no menu Settings / Secrets do AI Studio (e também na Vercel/GitHub) e salvou corretamente.";
    console.error(errorMsg, "Env Keys found:", Object.keys(process.env).filter(k => k.toLowerCase().includes("key") || k.toLowerCase().includes("gemini") || k === "lexiumbilingue"));
    throw new Error(errorMsg);
  }
  
  if (!aiClient) {
    aiClient = new GoogleGenAI({ 
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiClient;
}

// API Routes
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", time: new Date().toISOString(), env: process.env.NODE_ENV });
});

app.post("/api/evaluate", async (req, res) => {
  try {
    const { referenceText, base64Audio, mimeType } = req.body;
    if (!base64Audio) return res.status(400).json({ error: "Áudio não fornecido." });

    const ai = getGenAI();
    const prompt = `
      Você é um avaliador de proficiência em leitura de inglês para alunos do ensino fundamental 1. Sua principal tarefa é analisar gravações de áudio de crianças lendo e fornecer uma transcrição precisa, juntamente com uma análise detalhada dos erros de leitura.

      Input:
      1. Arquivo de áudio (incluído na mensagem).
      2. Texto de Referência: "${referenceText}"

      Instruções para a Análise:
      1. Transcrição Precisa: Transcreva o áudio lido pelo aluno para texto em inglês (transcricao_completa) com a maior precisão possível.
      2. Comparação e Detecção de Erros:
         - Compare a transcricao_completa com o texto_de_referencia fornecido.
         - Identifique palavras que foram omitidas, substituídas (com a palavra lida e a palavra correta), inseridas ou mal pronunciadas de forma significativa.
         - Para palavras mal pronunciadas, tente inferir a intenção da criança e aponte a discrepância no campo detalhes_erro.
      3. Segmentação: A análise deve ser segmentada por palavra, indicando o tempo de início e fim (inicio_audio_ms, fim_audio_ms) de cada palavra falada, e a correspondência com a palavra de referência.
      4. Confiança: Forneça um nível de confiança para cada transcrição de palavra (0.0 a 1.0).
      5. Considerações: A fala de crianças pode ser menos clara. Seja robusto a variações de sotaque.

      Retorne obrigatoriamente um objeto JSON com esta estrutura exata:
      {
        "texto_de_referencia_utilizado": string,
        "transcricao_completa": string,
        "analise_por_palavra": [
          {
            "palavra_referencia": string | null,
            "palavra_lida_transcrita": string | null,
            "status": "correta" | "mal_pronunciada" | "substituida" | "omitida" | "inserida",
            "detalhes_erro": string | null,
            "confianca_transcricao": number | null,
            "inicio_audio_ms": number | null,
            "fim_audio_ms": number | null
          }
        ],
        "resumo_erros": {
          "total_palavras_referencia": number,
          "total_palavras_lidas_corretas": number,
          "total_erros": number,
          "erros_por_tipo": {
            "mal_pronunciada": number,
            "substituida": number,
            "omitida": number,
            "inserida": number
          }
        }
      }
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: [
        {
          parts: [
            { text: prompt },
            {
              inlineData: {
                mimeType: mimeType || "audio/wav",
                data: base64Audio,
              },
            },
          ],
        },
      ],
      config: {
        responseMimeType: "application/json",
      },
    });

    const text = response.text;
    if (!text) throw new Error("AI returned empty response.");
    
    // Extract JSON if model wraps it in markdown blocks
    const jsonMatch = text.match(/\{[\s\S]*\}/);
    const jsonStr = jsonMatch ? jsonMatch[0] : text;

    res.json(JSON.parse(jsonStr));
  } catch (error: any) {
    console.error("Evaluate Route Error:", error);
    res.status(500).json({ error: error.message || "Erro na avaliação." });
  }
});

app.post("/api/evaluate-neurospot", async (req, res) => {
  try {
    const { targetWords, base64Audio, mimeType } = req.body;
    if (!base64Audio) return res.status(400).json({ error: "Áudio não fornecido." });

    const ai = getGenAI();
    const prompt = `
      Você atuará como um "detector de palavras-chave" altamente configurável, focado em identificar a presença de palavras específicas em uma gravação de áudio de alunos neurodivergentes e não alfabetizados.

      Input:
      1. Arquivo de áudio (incluído na mensagem).
      2. Lista de palavras-alvo (palavras_alvo_esperadas): [${targetWords.join(", ")}]

      Instruções para a Análise:
      1. Foco Exclusivo nas Palavras-Alvo: Identifique a presença de QUALQUER palavra da lista alvo no áudio.
      2. Tolerância Fonética: Demonstre alta tolerância a variações fonéticas e sotaques/pronúncias atípicas.
      3. Filtragem de Ruído: Ignore sons, vocalizações, hesitações ou palavras que não estejam na lista alvo.
      4. Detecção de Múltiplas Ocorrências: Registre cada vez que uma palavra for dita.
      5. Confiança: Forneça um score de confiança (0.0 a 1.0).

      Retorne obrigatoriamente um objeto JSON com esta estrutura exata:
      {
        "palavras_alvo_esperadas": [string],
        "palavras_reconhecidas": [
          {
            "palavra": string,
            "confianca": number,
            "timestamp_inicio_ms": number,
            "timestamp_fim_ms": number
          }
        ],
        "resumo_deteccao": {
          "total_palavras_alvo_esperadas": number,
          "total_palavras_detectadas_com_sucesso": number
        },
        "observacoes_adicionais": string
      }
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: [
        {
          parts: [
            { text: prompt },
            {
              inlineData: {
                mimeType: mimeType || "audio/wav",
                data: base64Audio,
              },
            },
          ],
        },
      ],
      config: {
        responseMimeType: "application/json",
      },
    });

    const text = response.text;
    if (!text) throw new Error("AI returned empty response.");
    
    // Extract JSON if model wraps it in markdown blocks
    const jsonMatch = text.match(/\{[\s\S]*\}/);
    const jsonStr = jsonMatch ? jsonMatch[0] : text;

    res.json(JSON.parse(jsonStr));
  } catch (error: any) {
    console.error("NeuroSpot Route Error:", error);
    res.status(500).json({ error: error.message || "Erro no NeuroSpot." });
  }
});

// Setup Vite or Static File Serving
async function setupMiddlewares() {
  if (process.env.NODE_ENV !== "production" && process.env.VERCEL !== "1") {
    // Dynamic import to avoid errors in production environments where vite might be missing
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    // The rewrite in vercel.json handles the SPA fallback, 
    // but in a custom server we still need this for non-Vercel prod runs.
    app.get("*", (req, res, next) => {
      if (req.path.startsWith("/api")) return next();
      res.sendFile(path.join(distPath, "index.html"), (err) => {
        if (err) res.status(404).send("Not found");
      });
    });
  }
}

setupMiddlewares();

// Start server if not in Vercel
if (process.env.VERCEL !== "1") {
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server started on port ${PORT}`);
  });
}

export default app;
