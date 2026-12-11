"""Comunicação serial com o Arduino (RF06).

Se a porta não abrir, entra em modo simulação: nada é enviado e a trava
física continua fechada (RNF05)."""
import time

import serial

import config


class Fechadura:
    def __init__(self, porta=config.PORTA_SERIAL, baud=config.BAUD_RATE):
        self.conexao = None
        if porta is None:
            print("[fechadura] Modo simulação (PORTA_SERIAL = None).")
            return
        try:
            self.conexao = serial.Serial(porta, baud, timeout=1)
            time.sleep(2)  # o Arduino Uno reinicia ao abrir a serial
            print(f"[fechadura] Conectado ao Arduino em {porta}.")
        except serial.SerialException as erro:
            print(f"[fechadura] Não conectou em {porta} ({erro}). Modo simulação.")

    @property
    def simulacao(self):
        return self.conexao is None

    def abrir(self):
        return self._enviar(config.COMANDO_ABRIR, "ABRIR")

    def fechar(self):
        return self._enviar(config.COMANDO_FECHAR, "FECHAR")

    def _enviar(self, comando, descricao):
        if self.conexao is None:
            print(f"[fechadura] (simulação) {descricao}")
            return False
        try:
            self.conexao.write(comando)
            self.conexao.flush()
            print(f"[fechadura] {descricao} enviado.")
            return True
        except serial.SerialException as erro:
            # Falha de comunicação: o Arduino fecha sozinho pelo temporizador.
            print(f"[fechadura] Erro na serial ({erro}). Modo simulação.")
            self.conexao = None
            return False

    def encerrar(self):
        if self.conexao is not None:
            self.fechar()
            self.conexao.close()
            self.conexao = None
