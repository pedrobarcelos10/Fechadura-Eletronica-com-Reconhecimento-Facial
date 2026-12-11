// Smart Lock - controle do servo SG90 pela serial USB (RF07).
//
// Ligação do SG90:  marrom -> GND | vermelho -> 5V | laranja -> pino 9
//
// Comandos recebidos do notebook:
//   'A' = abrir a trava (fecha sozinha após TEMPO_ABERTO)
//   'F' = fechar a trava
//
// RNF05: a trava começa fechada e sempre volta a fechar pelo temporizador,
// mesmo que a comunicação com o notebook caia.

#include <Servo.h>

const int PINO_SERVO = 9;
const int ANGULO_FECHADO = 0;
const int ANGULO_ABERTO = 90;
const unsigned long TEMPO_ABERTO = 5000;  // ms

Servo trava;
bool aberta = false;
unsigned long instanteAbertura = 0;

void fecharTrava() {
  trava.write(ANGULO_FECHADO);
  aberta = false;
  Serial.println("FECHADA");
}

void abrirTrava() {
  trava.write(ANGULO_ABERTO);
  aberta = true;
  instanteAbertura = millis();
  Serial.println("ABERTA");
}

void setup() {
  Serial.begin(9600);
  trava.attach(PINO_SERVO);
  fecharTrava();
}

void loop() {
  if (Serial.available() > 0) {
    char comando = Serial.read();
    if (comando == 'A') {
      abrirTrava();
    } else if (comando == 'F') {
      fecharTrava();
    }
  }

  if (aberta && millis() - instanteAbertura >= TEMPO_ABERTO) {
    fecharTrava();
  }
}
