pipeline {
    agent any

    environment {
        VENV_DIR = "${WORKSPACE}/.venv"
        IMAGE_NAME = "sms-spam-detector"
    }

    stages {
        stage('Setup & Unit Tests') {
            steps {
                sh '''
                    python3 -m venv "${VENV_DIR}"
                    . "${VENV_DIR}/bin/activate"
                    pip install --upgrade pip
                    pip install -r requirements.txt
                    pytest -v
                '''
            }
        }

        stage('Preprocess, Train & Quality Gate') {
            steps {
                sh '''
                    . "${VENV_DIR}/bin/activate"
                    python -m src.preprocess
                    python -m src.train
                    python -m src.evaluate
                '''
            }
        }

        stage('Docker Build') {
            steps {
                sh '''
                    docker build -t "${IMAGE_NAME}:${BUILD_NUMBER}" -t "${IMAGE_NAME}:latest" .
                '''
            }
        }
    }

    post {
        success {
            echo "Pipeline passed quality gates and built Docker image ${IMAGE_NAME}:latest."
        }
        failure {
            echo "Pipeline failed—check unit tests, quality gate thresholds (acc >= 0.97, spam F1 >= 0.90), or Docker build."
        }
    }
}
