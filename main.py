import whisper
from pathlib import Path


def transcribe_audio(audio_path: str, model_size: str = "large") -> str:
    """
    Transcribes an audio file using the OpenAI Whisper speech recognition model.

    This function loads a Whisper model of the specified size and performs
    automatic speech recognition (ASR) on the provided audio file. The
    resulting transcription text is returned as a string.

    Supported model sizes include:
    tiny, base, small, medium, large

    Args:
        audio_path (str):
            Path to the audio file that will be transcribed. The file should be
            in a format supported by FFmpeg (e.g., mp3, wav, m4a).

        model_size (str, optional):
            Size of the Whisper model to load. Larger models generally provide
            better transcription accuracy but require more computational
            resources. Defaults to "small".

    Returns:
        str:
            The transcribed text extracted from the audio file.

    Raises:
        RuntimeError:
            If the Whisper model fails to load or transcription fails.

    Side Effects:
        Prints status messages to the console indicating model loading
        and transcription progress.
    """

    # INFORMA AO USUÁRIO QUAL MODELO WHISPER ESTÁ SENDO CARREGADO
    print(f"Carregando modelo: {model_size}")

    # CARREGA O MODELO WHISPER DE ACORDO COM O TAMANHO ESPECIFICADO
    model = whisper.load_model(model_size)

    # INFORMA QUAL ARQUIVO DE ÁUDIO ESTÁ SENDO PROCESSADO
    print(f"Transcrevendo: {audio_path}")

    # EXECUTA O PROCESSO DE TRANSCRIÇÃO DO ÁUDIO UTILIZANDO O MODELO CARREGADO
    result = model.transcribe(
                audio_path, 
                fp16=False,
                beam_size=5,
                language='pt', 
                task='transcribe',
                initial_prompt='Aula sobre inferência estatística')

    # RETORNA APENAS O TEXTO TRANSCRITO DO RESULTADO GERADO PELO WHISPER
    return result["text"]


def save_transcription(text: str, output_file: str):
    """
    Saves a transcription text into a file.

    This function receives a text string containing a transcription and writes
    it to a file on disk using UTF-8 encoding.

    Args:
        text (str):
            The transcription text that will be written to the file.

        output_file (str):
            Path to the output file where the transcription will be stored.

    Returns:
        None

    Side Effects:
        Creates or overwrites a file on disk with the provided transcription.
    """

    # ABRE O ARQUIVO DE SAÍDA EM MODO DE ESCRITA UTILIZANDO CODIFICAÇÃO UTF-8
    with open(output_file, "w", encoding="utf-8") as f:
        # ESCREVE O TEXTO DA TRANSCRIÇÃO DENTRO DO ARQUIVO
        f.write(text)


# VERIFICA SE O SCRIPT ESTÁ SENDO EXECUTADO DIRETAMENTE (E NÃO IMPORTADO COMO MÓDULO)
if __name__ == "__main__":

    # DEFINE O CAMINHO DO ARQUIVO DE ÁUDIO QUE SERÁ TRANSCRITO
    audio_file = "teste.mp4"

    # DEFINE O NOME DO ARQUIVO ONDE A TRANSCRIÇÃO SERÁ SALVA
    output_file = f"transcricao_{audio_file}.txt"

    # EXECUTA A FUNÇÃO DE TRANSCRIÇÃO UTILIZANDO O MODELO "BASE"
    text = transcribe_audio(audio_file, "base")

    # EXIBE UM TÍTULO PARA A SAÍDA DA TRANSCRIÇÃO NO TERMINAL
    print(f"\nTranscrição: {audio_file}")

    # IMPRIME NO TERMINAL O TEXTO TRANSCRITO
    print(text)

    # SALVA O TEXTO TRANSCRITO EM UM ARQUIVO NO DISCO
    save_transcription(text, output_file)

    # INFORMA AO USUÁRIO O CAMINHO DO ARQUIVO GERADO
    print(f"\nArquivo salvo em: {output_file}")