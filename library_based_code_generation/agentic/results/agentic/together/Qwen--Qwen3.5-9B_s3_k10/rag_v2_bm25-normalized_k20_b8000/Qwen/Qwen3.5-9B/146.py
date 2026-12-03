import kubernetes
from kubernetes import client, config
from kubernetes.client.rest import ApiException
from typing import Tuple, Dict, Any

def create_deployment(name: str, image: str, port: int) -> client.V1Deployment:
    """Creates a Kubernetes Deployment."""
    try:
        deployment = client.V1Deployment(
            api_version="apps/v1",
            kind="Deployment",
            metadata=client.V1ObjectMeta(name=name),
            spec=client.V1DeploymentSpec(
                replicas=1,
                selector=client.V1LabelSelector(match_labels={"app": name}),
                template=client.V1PodTemplateSpec(
                    metadata=client.V1ObjectMeta(labels={"app": name}),
                    spec=client.V1PodSpec(
                        containers=[
                            client.V1Container(
                                name=name,
                                image=image,
                                ports=[
                                    client.V1ContainerPort(container_port=port)
                                ]
                            )
                        ]
                    )
                )
            )
        )
        api_instance = client.AppsV1Api()
        api_instance.create_namespaced_deployment(body=deployment, namespace="default")
        return deployment
    except ApiException as e:
        print(f"Failed to create deployment: {e}")
        raise

def create_service(name: str, port: int) -> client.V1Service:
    """Creates a Kubernetes Service associated with the deployment."""
    try:
        service = client.V1Service(
            api_version="v1",
            kind="Service",
            metadata=client.V1ObjectMeta(name=name),
            spec=client.V1ServiceSpec(
                selector={"app": name},
                ports=[
                    client.V1ServicePort(
                        port=port,
                        target_port=port,
                        name="http"
                    )
                ],
                type="ClusterIP"
            )
        )
        api_instance = client.CoreV1Api()
        api_instance.create_namespaced_service(body=service, namespace="default")
        return service
    except ApiException as e:
        print(f"Failed to create service: {e}")
        raise

def create_ingress(name: str, host: str, path: str, service_name: str, service_port: int) -> client.V1Ingress:
    """Creates a Kubernetes Ingress for external access."""
    try:
        ingress = client.V1Ingress(
            api_version="networking.k8s.io/v1",
            kind="Ingress",
            metadata=client.V1ObjectMeta(name=name),
            spec=client.V1IngressSpec(
                rules=[
                    client.V1IngressRule(
                        host=host,
                        http=client.V1HTTPIngressRuleValue(
                            paths=[
                                client.V1HTTPIngressPath(
                                    path=path,
                                    path_type="Prefix",
                                    backend=client.V1IngressBackend(
                                        service=client.V1IngressServiceBackend(
                                            name=service_name,
                                            port=client.V1ServiceBackendPort(number=service_port)
                                        )
                                    )
                                )
                            ]
                        )
                    )
                ]
            )
        )
        api_instance = client.NetworkingV1Api()
        api_instance.create_namespaced_ingress(body=ingress, namespace="default")
        return ingress
    except ApiException as e:
        print(f"Failed to create ingress: {e}")
        raise

def main():
    # Load local Kubernetes configuration
    config.load_kube_config()
    
    # Initialize API clients
    v1 = client.CoreV1Api()
    apps_v1 = client.AppsV1Api()
    networking_v1 = client.NetworkingV1Api()
    
    # Configuration parameters
    DEPLOYMENT_NAME = "my-app"
    CONTAINER_IMAGE = "nginx:latest"
    CONTAINER_PORT = 80
    SERVICE_PORT = 80
    INGRESS_HOST = "my-app.example.com"
    INGRESS_PATH = "/"
    
    try:
        # Create Deployment
        print(f"Creating deployment {DEPLOYMENT_NAME}...")
        create_deployment(DEPLOYMENT_NAME, CONTAINER_IMAGE, CONTAINER_PORT)
        
        # Create Service
        print(f"Creating service {DEPLOYMENT_NAME}...")
        create_service(DEPLOYMENT_NAME, SERVICE_PORT)
        
        # Create Ingress
        print(f"Creating ingress {DEPLOYMENT_NAME}...")
        create_ingress(
            name=DEPLOYMENT_NAME,
            host=INGRESS_HOST,
            path=INGRESS_PATH,
            service_name=DEPLOYMENT_NAME,
            service_port=SERVICE_PORT
        )
        
        print("All resources created successfully.")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        raise

if __name__ == "__main__":
    main()