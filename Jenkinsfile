pipeline {

    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        skipDefaultCheckout(true)
        timeout(time: 90, unit: 'MINUTES')
    }

    environment {
        IMAGE_NAME = "smart-maintenance-mlops:jenkins"
        DOCKER_BUILDKIT = '1'
        BUILDKIT_PROGRESS = 'plain'
    }

    stages {

        stage('Checkout') {
            steps {
                checkout scm
                sh 'git log -1 --oneline'
            }
        }

        stage('Verification Docker') {
            steps {
                sh 'docker version'
            }
        }

        stage('Verification des fichiers') {
            steps {
                sh '''
                    test -f docker/Dockerfile
                    test -f ci/run-ci.sh
                    test -f ci/entrainer_ci.py
                    test -f tests/test_ci.py

                    bash -n ci/run-ci.sh
                '''
            }
        }

        stage('Entrainement et tests') {
            steps {
                sh '''
                    bash ci/run-ci.sh "$IMAGE_NAME"
                '''
            }
        }

        stage('Verification image Docker') {
            steps {
                sh '''
                    docker image inspect "$IMAGE_NAME"

                    docker run --rm \
                        --entrypoint python \
                        "$IMAGE_NAME" \
                        -c "import fastapi; import mlflow; print('Imports OK')"
                '''
            }
        }
    }

    post {

        success {
            echo 'Pipeline Jenkins termine avec succes.'
        }

        failure {
            echo 'Echec du pipeline Jenkins.'
        }

        always {
            echo 'Fin de execution du pipeline.'
        }
    }
}